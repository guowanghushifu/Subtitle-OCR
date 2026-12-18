"""Score a completed whole-source run against independent frame annotations."""

import argparse
import json
from pathlib import Path

if __package__:
    from .evaluate_ocr import content_metrics, evaluate
    from .ocr_metrics import summary
else:
    from evaluate_ocr import content_metrics, evaluate
    from ocr_metrics import summary


def score(run, annotations):
    result = []
    for name, start, end, rate, truth, *_ in annotations:
        if not run["source"].startswith(name):
            continue
        if end > run["duration"] or end <= start:
            raise ValueError("Invalid window")
        rows = [
            [(max(a, start) - start) * rate, (min(b, end) - start) * rate, text]
            for a, b, text in run["entries"]
            if b > start + 1e-6 and a < end - 1e-6
        ]
        matches, errors = evaluate(truth, rows, rate)
        result.append(
            {
                "window": [start, end],
                "gold": len(truth),
                "errors": errors,
                "output": rows,
                **content_metrics(truth, rows, matches),
                **summary(truth, rows, rate, end - start),
            }
        )
    if not result:
        raise ValueError("No annotations match this source")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("gold", type=Path, nargs="+")
    args = parser.parse_args()
    annotations = [row for path in args.gold for row in json.loads(path.read_text(encoding="utf8"))]
    run = json.loads(args.run.read_text(encoding="utf8"))
    print(json.dumps(score(run, annotations), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
