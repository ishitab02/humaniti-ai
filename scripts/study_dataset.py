"""Print transcript signals for every sample class.

uv run python scripts/study_dataset.py [--json data/study.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from class_quality import features as F
from class_quality.dataset import iter_samples
from class_quality.transcript import load_vtt

ORDER = {"Excellent": 0, "Good": 1, "Average": 2, "Poor": 3, None: 4}

COLUMNS = [
    ("grade", lambda s, f: s.grade or "-"),
    ("class", lambda s, f: s.id),
    ("span", lambda s, f: f.span_min),
    ("coverage", lambda s, f: f.speech_coverage),
    ("gaps>30s", lambda s, f: f.dead_air_count),
    ("gap_min", lambda s, f: f.dead_air_total_min),
    ("media_min", lambda s, f: f.media_min),
    ("t_share", lambda s, f: f.teacher_talk_share),
    ("sw/min", lambda s, f: f.teacher_to_student_switches_per_min),
    ("kids", lambda s, f: f.n_students_spoke),
    ("named", lambda s, f: len(f.students_named_by_teacher)),
    ("top_kid", lambda s, f: f.top_student_share),
    ("q/min", lambda s, f: f.teacher_questions_per_min),
    ("kid_w/turn", lambda s, f: f.mean_student_turn_words),
    ("rapport", lambda s, f: len(f.opening_rapport)),
    ("recap@min", lambda s, f: f.minutes_to_first_recap),
    ("hw", lambda s, f: len(f.homework)),
    ("summary", lambda s, f: len(f.closing_summary)),
    ("next", lambda s, f: len(f.closing_next_class)),
    ("praise/min", lambda s, f: f.praise_per_min),
    ("av_issue", lambda s, f: len(f.av_issue_mentions)),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, help="write full features (contains names; keep under data/)")
    args = ap.parse_args()

    rows, full = [], {}
    for s in sorted(iter_samples(include_demo=True), key=lambda s: (ORDER[s.grade], s.id)):
        t = load_vtt(s.vtt.read_text(encoding="utf-8", errors="ignore"))
        f = F.compute(t)
        rows.append([fn(s, f) for _, fn in COLUMNS])
        full[s.id] = {"grade": s.grade, **f.to_dict()}

    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, (h, _) in enumerate(COLUMNS)]
    print("  ".join(h.ljust(w) for (h, _), w in zip(COLUMNS, widths)))
    for r in rows:
        print("  ".join(str(v).ljust(w) for v, w in zip(r, widths)))

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(full, indent=2, ensure_ascii=False))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
