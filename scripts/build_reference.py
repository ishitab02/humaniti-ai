"""Build class_quality/reference.json (per-grade medians, no names)."""

from __future__ import annotations

import json

from cache import load_class

from class_quality.dataset import iter_samples
from class_quality.reference import COMMENTS_PATH, EXAMPLE_SIGNALS, EXAMPLES_PATH, REFERENCE_PATH, aggregate


def rows(exclude: str | None = None) -> list[tuple[str, dict]]:
    out = []
    for s in iter_samples():
        if s.id == exclude:
            continue
        _, f, vis = load_class(s)
        out.append((s.grade, f.to_dict() | (vis.to_dict() if vis else {})))
    return out


def examples() -> list[dict]:
    comments = json.loads(COMMENTS_PATH.read_text())
    out = []
    for s in iter_samples():
        _, f, vis = load_class(s)
        m = f.to_dict() | (vis.to_dict() if vis else {})
        out.append({"id": s.id, "grade": s.grade, "comment": comments[s.id]["comment"],
                    "signals": {k: m.get(k) for k in EXAMPLE_SIGNALS}})
    return out


if __name__ == "__main__":
    ref = aggregate(rows())
    REFERENCE_PATH.write_text(json.dumps(ref, indent=2))
    EXAMPLES_PATH.write_text(json.dumps(examples(), indent=2))
    print(json.dumps(ref, indent=2))
