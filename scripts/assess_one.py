"""Assess one sample class: uv run python scripts/assess_one.py excellent-B491 [--loo]"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from build_reference import rows
from cache import load_class
from dotenv import load_dotenv

from class_quality.dataset import iter_samples
from class_quality.judge import assess
from class_quality.llm import LLM
from class_quality.reference import aggregate
from class_quality.reference import load as load_reference


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("sample_id")
    ap.add_argument("--loo", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    s = next(x for x in iter_samples(include_demo=True) if x.id == args.sample_id)
    t, f, vis = load_class(s)
    ref = aggregate(rows(exclude=s.id)) if args.loo else load_reference()
    llm = LLM()
    t0 = time.time()
    a = assess(t, f, llm, reference=ref, visual=vis)
    print(f"{s.id}: label={s.grade}  predicted={a.grade} (score {a.rubric_score}, holistic {a.holistic_grade}, "
          f"confidence {a.confidence})  [{llm.label}, {time.time() - t0:.0f}s]")
    for d in a.judgement.dimensions:
        print(f"  {d.id:10s} {d.score}  {d.rationale}")
        for e in d.evidence:
            print(f"      [{e.timestamp}] {e.observation}")
    print("  strengths:", *a.judgement.strengths, sep="\n    - ")
    print("  improvements:", *a.judgement.improvements, sep="\n    - ")
    if a.limitations:
        print("  limitations:", *a.limitations, sep="\n    - ")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"id": s.id, "label": s.grade, "grade": a.grade, "score": a.rubric_score,
                                        "holistic": a.holistic_grade, "confidence": a.confidence,
                                        "judgement": a.judgement.model_dump()}, indent=2))


if __name__ == "__main__":
    main()
