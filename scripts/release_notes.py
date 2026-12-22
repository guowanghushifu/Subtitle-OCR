"""Generate the Markdown shared by GitHub Releases and the in-app updater."""

from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

HEADINGS = {
    "feat": "✨ 新增功能",
    "fix": "🐛 问题修复",
    "perf": "⚡ 性能优化",
    "refactor": "🔧 功能优化",
    "other": "其他变更",
}
SUBJECT = re.compile(r"([\w-]+)(?:\(([^)]+)\))?!?:\s+(.+)")
START = "<!-- subtitle-ocr:notes:start -->"
END = "<!-- subtitle-ocr:notes:end -->"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], encoding="utf-8").strip()


def changes(tag: str, url: str) -> tuple[list[str], str]:
    ref = f"refs/tags/{tag}"
    # Follow the release branch, ignoring tags on merged feature branches.
    previous = git(
        "describe", "--tags", "--first-parent", "--abbrev=0", "--always",
        "--match=v[0-9]*", f"--exclude={tag}", ref,
    )
    # With no earlier tag, --always returns a commit hash.
    has_previous = previous.startswith("v")
    revision = f"refs/tags/{previous}..{ref}" if has_previous else ref
    log = git("log", "--no-merges", "--reverse", "--format=%H %s", revision, "--")
    groups = {key: [] for key in HEADINGS}
    for line in log.split("\n"):
        sha, _, subject = line.partition(" ")
        if not subject:
            continue
        kind = "other"
        match = SUBJECT.fullmatch(subject)
        if match:
            prefix, scope, subject = match.groups()
            prefix = prefix.lower()
            if prefix in {"docs", "test", "ci"} or (prefix == "chore" and scope == "release"):
                continue
            if prefix in HEADINGS:
                kind = prefix
        # Keep commit subjects as text, including any Markdown or HTML.
        text = re.sub(r"([\\`*_\[\]])", r"\\\1", html.escape(subject, quote=False))
        groups[kind].append(f"- {text} ([{sha[:7]}]({url}/commit/{sha}))")

    lines = []
    for key, entries in groups.items():
        if entries:
            lines.extend([f"### {HEADINGS[key]}", "", *entries, ""])
    if not lines:
        lines.extend(["本次发布没有单独列出的功能变更，详情请查看完整变更记录。", ""])
    current = quote(tag, safe="")
    link = f"compare/{quote(previous, safe='')}...{current}" if has_previous else f"commits/{current}"
    return lines, f"[完整变更记录]({url}/{link})"


def release_notes(tag: str, repo: str, assets: set[str], body: str = "") -> str:
    # Preserve hand-written notes on reruns, including releases from older workflows.
    before, start, rest = body.partition(START)
    _, end, after = rest.partition(END)
    if body.strip() and not (start and end):
        return ""

    url = f"https://github.com/{repo}"
    lines, changelog = changes(tag, url)
    downloads = []
    for platform, suffix in (
        ("macOS Apple Silicon", "macOS-arm64.dmg"),
        ("Windows x64", "Windows-x64.exe"),
    ):
        name = f"SubtitleOCR-{tag}-{suffix}"
        if name in assets:
            link = f"{url}/releases/download/{quote(tag, safe='')}/{quote(name, safe='')}"
            downloads.append(f"- {platform} · [{name}]({link})")
    if downloads:
        lines.extend(["### 📦 下载说明", "", *downloads, ""])
    block = "\n".join([START, *lines, changelog, END])
    return before + block + after


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--assets", type=Path, nargs="*", default=[])
    parser.add_argument("--existing", type=Path)
    args = parser.parse_args()
    existing = json.loads(args.existing.read_text(encoding="utf-8")) if args.existing else {}
    assets = {path.name for path in args.assets}
    assets.update(item["name"] for item in existing.get("assets", []))
    notes = release_notes(args.tag, args.repo, assets, existing.get("body") or "")
    if notes:
        print(notes, end="")


if __name__ == "__main__":
    main()
