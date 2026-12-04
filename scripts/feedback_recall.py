"""Check how many of the assessor's points each report raises.

uv run python scripts/feedback_recall.py <run> [--write]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from class_quality.llm import LLM
from class_quality.reference import COMMENTS_PATH

ROOT = Path(__file__).resolve().parents[1]


class PointCheck(BaseModel):
    point: str
    verdict: Literal["covered", "partly", "missed", "contradicted"]
    why: str = Field(description="One short sentence")


class Recall(BaseModel):
    points: list[PointCheck]


SYSTEM = """You audit an automated class-quality report against a human assessor's notes.
Split the assessor's comment into its distinct points (each praise or criticism is one point). For each point
decide whether the automated report raises the same observation: covered (clearly the same point), partly
(related but vaguer or weaker), missed (not mentioned), contradicted (the report says the opposite).
Judge meaning, not wording. Return JSON."""


def report_text(j: dict) -> str:
    lines = [f"- {d['id']} ({d['score']}/4): {d['rationale']}" for d in j["dimensions"]]
    lines += [f"- strength: {s}" for s in j["strengths"]] + [f"- improvement: {s}" for s in j["improvements"]]
    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    run_dir = ROOT / "eval" / "runs" / args.run
    comments = json.loads(COMMENTS_PATH.read_text())
    llm = LLM()
    results = {}
    for p in sorted(run_dir.glob("*__r0.json")):
        d = json.loads(p.read_text())
        user = (f"Assessor's comment (graded {d['label']}):\n{comments[d['id']]['comment']}\n\n"
                f"Automated report (graded {d['grade']}):\n{report_text(d['judgement'])}")
        r = llm.json(SYSTEM, user, Recall)
        score = {"covered": 1.0, "partly": 0.5, "missed": 0.0, "contradicted": 0.0}
        rec = statistics.mean(score[x.verdict] for x in r.points) if r.points else 0.0
        results[d["id"]] = {"recall": round(rec, 2), "points": [x.model_dump() for x in r.points]}
        print(f"{d['id']:22s} recall={rec:.2f}  " + "; ".join(f"{x.verdict}" for x in r.points))
    (run_dir / "recall.json").write_text(json.dumps(results, indent=2))
    allpts = [x for v in results.values() for x in v["points"]]
    counts = {k: sum(x["verdict"] == k for x in allpts) for k in ["covered", "partly", "missed", "contradicted"]}
    mean = statistics.mean(v["recall"] for v in results.values())
    summary = (f"\n### Feedback recall (run `{args.run}`)\n\nDoes the report raise the points the human assessor "
               f"wrote? An LLM auditor split each assessor comment into points and checked each against our report "
               f"(covered = 1, partly = 0.5).\n\n- Mean recall per class: **{mean:.0%}**\n"
               f"- All {len(allpts)} assessor points: {counts['covered']} covered, {counts['partly']} partly, "
               f"{counts['missed']} missed, {counts['contradicted']} contradicted\n\n| Class | Recall |\n|---|---|\n"
               + "\n".join(f"| {k} | {v['recall']:.0%} |" for k, v in results.items()) + "\n")
    print(summary)
    if args.write:
        res = ROOT / "eval" / "RESULTS.md"
        res.write_text(res.read_text() + summary)


if __name__ == "__main__":
    main()
