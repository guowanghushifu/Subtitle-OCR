"""Compact, per-video evidence for decisions between complete OCR readings."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from statistics import mean
from unicodedata import category

import cv2
import numpy as np

from .timeline import transcript

REVIEW_SCORE = 0.95


@dataclass(slots=True)
class Glyph:
    position: int
    step: int
    char: str
    score: float
    other: str
    other_score: float
    ink: np.ndarray | None

    @property
    def kind(self) -> str:
        if self.char.isspace():
            return "space"
        return "punctuation" if category(self.char).startswith("P") else "body"


@dataclass(slots=True)
class LineEvidence:
    text: str
    confidence: float
    glyphs: list[Glyph] = field(default_factory=list)
    retry: list[tuple[str, float]] = field(default_factory=list)
    masked: list[tuple[str, float]] = field(default_factory=list)

    @property
    def disputed(self):
        return [g for g in self.glyphs if g.score < REVIEW_SCORE]

    def summary(self):
        groups = defaultdict(list)
        for g in self.glyphs:
            groups[g.kind].append(g.score)
        return {
            "first": (self.text, self.confidence),
            "mean": {k: mean(v) for k, v in groups.items()},
            "disputed": [
                (g.position, g.step, g.char, g.score, g.other, g.other_score)
                for g in self.disputed
            ],
            "retry": self.retry,
            "masked": self.masked,
        }

    def note(self):
        notes = []
        for g in self.disputed:
            if g.kind == "space":
                notes.append("空格")
            elif g.kind == "punctuation":
                notes.append(f"标点 {g.char}")
            elif g.other and g.other_score >= 0.05:
                notes.append(f"第 {g.position + 1} 字 {g.char} / {g.other}")
            else:
                notes.append(f"第 {g.position + 1} 字 {g.char}")
        return "、".join(dict.fromkeys(notes))


def measure_line(text, confidence, probs, alphabet, views):
    """Follow CTC collapse and map its runs back to a normalized stroke image."""
    result = LineEvidence(text, confidence)
    if not text or probs is None or not len(probs) or not alphabet:
        return result
    ids = probs.argmax(axis=1)
    steps = np.flatnonzero((ids != 0) & np.r_[True, ids[1:] != ids[:-1]])
    if not len(steps):
        return result
    # The decoder can recover extra spaces from blank runs. Never shift a
    # character template onto another glyph if this alignment is uncertain.
    raw = "".join(alphabet[ids[i]] for i in steps)
    if raw.replace(" ", "") != text.replace(" ", ""):
        return result
    image = views.views[max(0, views.raw_view_offset - 1)] if views.views else None
    gray = None
    if image is not None and image.size:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        gray = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, None)
    pos = 0
    for j, step in enumerate(steps):
        char = alphabet[ids[step]]
        if char == " " and not text.startswith(" ", pos):
            continue
        pos = text.find(char, pos)
        if pos < 0:
            return LineEvidence(text, confidence)
        scores = probs[step]
        top = int(ids[step])
        score = float(scores[top])
        other, second = "", 0.0
        if score < REVIEW_SCORE and len(scores) > 1:
            first, second_id = np.argpartition(scores, -2)[-2:]
            alt = int(second_id if first == top else first)
            other, second = alphabet[alt] if alt else "", float(scores[alt])
        ink = None
        if gray is not None and char.isalnum():
            # Bound the support by the neighbouring emission centres. The
            # only retained pixels are unit-length 16 x 16 gradient vectors.
            scale = gray.shape[1] / len(ids)
            left = round((steps[j - 1] + step + 1) * scale / 2) if j else 0
            right = round((step + steps[j + 1] + 1) * scale / 2) if j + 1 < len(steps) else gray.shape[1]
            if right - left >= 4:
                ink = cv2.resize(gray[:, left:right], (16, 16), interpolation=cv2.INTER_AREA)
                ink = ink.astype(np.float32).ravel()
                ink -= ink.mean()
                norm = float(np.linalg.norm(ink))
                ink = ink / norm if norm > 1 else None
        result.glyphs.append(Glyph(pos, int(step), char, score, other, second, ink))
        pos += len(char)
    return result


class GlyphLibrary:
    """One template per event and character, scoped to a role and row."""

    def __init__(self):
        self.examples = defaultdict(dict)

    def learn(self, key, line, readings):
        if line.confidence < REVIEW_SCORE or sum(
            t == line.text and c >= REVIEW_SCORE for t, c in readings
        ) < 2:
            return
        for g in line.glyphs:
            if g.score >= 0.99 and g.ink is not None:
                items = self.examples[key, g.char]
                if len(items) < 12:
                    items.setdefault(id(line), g.ink)

    def _match(self, key, line, glyph, char):
        scores = sorted(
            float(x @ glyph.ink)
            for source, x in self.examples.get((key, char), {}).items()
            if source != id(line)
        )
        return scores[-2] if len(scores) >= 2 else None

    def choose(self, key, line, readings):
        """Only accept a whole observed alternative at a disputed position."""
        choices = []
        for g in line.disputed:
            if g.ink is None or not g.other.isalnum() or g.other_score < 0.05:
                continue
            alt = line.text[:g.position] + g.other + line.text[g.position + len(g.char):]
            scores = [c for t, c in readings if t == alt]
            if not scores:
                continue
            original = self._match(key, line, g, g.char)
            support = self._match(key, line, g, g.other)
            if original is not None and support is not None and support > max(.75, original + .12):
                choices.append((alt, mean(scores)))
        return choices[0] if len(choices) == 1 else None


def select_line(line, initial, common, current, confirmed, library, key, resolve=transcript):
    """Resolve competing views without counting a second scale as a new frame."""

    text, score = current
    if line.masked:
        candidate = confirmed_foreground(line.masked, current)
        if candidate:
            return candidate, "foreground"
        return current, "unresolved_foreground"
    if text != line.text:
        # The spatial separator/phase check already verified a different reading.
        return current, "separator"
    visual = library.choose(key, line, initial + line.retry)
    if visual:
        return visual, "glyph"
    if len(line.retry) >= 2:
        alternative = line.retry[0][0]
        if alternative and alternative != text and all(t == alternative for t, _ in line.retry):
            # Resizing can systematically erase a separator or change a
            # glyph. A higher score on that same set of pixels cannot break
            # a disagreement between independently observed spellings.
            if any(t == text for t, _ in initial):
                return current, "scale_conflict"
            quality = mean(c for _, c in line.retry)
            if sum(t == alternative for t, _ in initial) >= 2 and quality > score:
                return (alternative, quality), "scale"
    if common:
        # Compare the old spelling on the expanded observations. It must
        # survive a different crop to displace the new reading.
        prior = resolve(common, text, score, confirmed)
        if prior[0] != text and any(t == prior[0] for t, _ in line.retry):
            support = [c for t, c in initial if t == prior[0]]
            if support and mean(support) >= score:
                return (prior[0], mean(support)), "common"
    selected = resolve(initial, text, score, confirmed)
    return selected, "first" if selected[0] == text else "initial"


def confirmed_foreground(readings, original):
    """Compare independent masked crops without pooling their scores with the raw read."""
    counts = Counter(t for t, _ in readings if t)
    if not counts:
        return None
    text, n = counts.most_common(1)[0]
    if n < 2 or n * 2 <= len(readings):
        return None
    if text == original[0]:
        return original
    confidence = mean(c for t, c in readings if t == text)
    if confidence < REVIEW_SCORE:
        return None
    # Never lose a separator just because the masking operation removed it.
    def body(value):
        return "".join(c for c in value if not c.isspace() and not category(c).startswith("P"))

    if body(original[0]) == body(text) and len(text) <= len(original[0]):
        return original
    return text, confidence
