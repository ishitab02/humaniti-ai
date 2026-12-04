"""Judge every labelled class (leave-one-out) and save results to eval/runs/<name>/.

uv run python scripts/evaluate.py --name v5 [--repeat 2] [--ablation no_visual|transcript_only] [--examples]
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from build_reference import rows
from cache import load_class
from dotenv import load_dotenv

from class_quality.dataset import iter_samples
from class_quality.judge import assess
from class_quality.llm import LLM, BudgetExceeded
from class_quality.reference import aggregate, load_examples

RUNS = Path(__file__).resolve().parents[1] / "eval" / "runs"


def _examples(exclude: str, args) -> list[dict]:
    ex = load_examples(exclude=exclude)
    return [{k: v for k, v in e.items() if k != "signals"} for e in ex] if args.comments_only else ex


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="full")
    ap.add_argument("--ablation", choices=["full", "no_visual", "transcript_only"], default="full")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--only", nargs="*", help="class ids to run (default: all labelled)")
    ap.add_argument("--examples", action="store_true",
                    help="calibrate the judge with the other classes' assessor comments (leave-one-out)")
    ap.add_argument("--comments-only", action="store_true",
                    help="with --examples: show only the assessor comments, not each example's signals")
    args = ap.parse_args()

    out_dir = RUNS / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = LLM()
    samples = [s for s in iter_samples() if not args.only or s.id in args.only]
    for r in range(args.repeat):
        for s in samples:
            path = out_dir / f"{s.id}__r{r}.json"
            if path.exists():
                continue  # resumable
            t, f, vis = load_class(s)
            ref = aggregate(rows(exclude=s.id))  # leave-one-out
            t0 = time.time()
            try:
                a = assess(t, f, llm, reference=ref if args.ablation != "transcript_only" else None,
                           visual=vis if args.ablation == "full" else None,
                           include_signals=args.ablation != "transcript_only",
                           examples=_examples(s.id, args) if args.examples else None)
            except BudgetExceeded as e:  # stop the whole run
                print(f"STOPPED: {e}")
                raise SystemExit(2) from e
            except Exception as e:
                print(f"[{s.id} r{r}] FAILED: {e}")
                continue
            secs = time.time() - t0
            path.write_text(json.dumps({
                "id": s.id, "label": s.grade, "run": r, "ablation": args.ablation, "model": llm.label,
                "examples": args.examples and ("comments" if args.comments_only else "comments+signals"),
                "seconds": round(secs), "grade": a.grade, "score": a.rubric_score, "holistic": a.holistic_grade,
                "confidence": a.confidence, "unverified": a.unverified_evidence,
                "judgement": a.judgement.model_dump(),
            }, indent=2))
            print(f"[{s.id} r{r}] label={s.grade:9s} grade={a.grade:9s} score={a.rubric_score} "
                  f"holistic={a.holistic_grade} ({secs:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
