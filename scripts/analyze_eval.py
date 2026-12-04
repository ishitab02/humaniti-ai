"""Accuracy, rank correlation and consistency for evaluation runs.

uv run python scripts/analyze_eval.py <run> [<run> ...] [--write]
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

from class_quality.rubric import DIMENSION_IDS, GRADE_CUTOFFS, GRADES, grade_for, standards_failures

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "eval" / "runs"
RESULTS = ROOT / "eval" / "RESULTS.md"
VISUAL_CACHE = ROOT / "data" / "cache"


def visual(sid: str) -> dict | None:
    p = VISUAL_CACHE / f"{sid}.visual.json"
    return json.loads(p.read_text()) if p.exists() else None


def with_standards(pred: int, sid: str) -> int:
    """Apply the D14 professional-standards rule to a predicted grade index."""
    return G["Poor"] if standards_failures(visual(sid)) else pred
G = {g: i for i, g in enumerate(GRADES)}


def load(name: str) -> dict[str, list[dict]]:
    by_class: dict[str, list[dict]] = defaultdict(list)
    for p in sorted((RUNS / name).glob("*__r*.json")):
        d = json.loads(p.read_text())
        by_class[d["id"]].append(d)
    return dict(by_class)


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else 0.0


def fit_cutoffs(scores: list[float], labels: list[int]) -> list[tuple[float, str]]:
    """Choose 3 thresholds (Average/Good/Excellent lower bounds) maximising exact, then within-one accuracy,
    then closeness to the default cut-offs (so ties don't produce arbitrary thresholds)."""
    xs = sorted(set(scores))
    cands = sorted({round((a + b) / 2, 3) for a, b in zip(xs, xs[1:])} | {0.5, 4.5})
    default = [c for c, _ in sorted(GRADE_CUTOFFS)]
    best, best_key = None, None
    for t in itertools.combinations(cands, 3):
        pred = [sum(s >= c for c in t) for s in scores]
        exact = sum(p == y for p, y in zip(pred, labels))
        within = sum(abs(p - y) <= 1 for p, y in zip(pred, labels))
        dist = -sum((a - b) ** 2 for a, b in zip(t, default))
        key = (exact, within, dist)
        if best_key is None or key > best_key:
            best, best_key = t, key
    return [(best[2], "Excellent"), (best[1], "Good"), (best[0], "Average")]


def analyse(name: str) -> tuple[str, dict]:
    data = load(name)
    ids = sorted(data, key=lambda i: (G[data[i][0]["label"]], i), reverse=True)
    labels = [G[data[i][0]["label"]] for i in ids]
    scores = [statistics.mean(r["score"] for r in data[i]) for i in ids]
    holistic = [statistics.mode([G[r["holistic"]] for r in data[i]]) for i in ids]
    default_pred = [G[grade_for(s)] for s in scores]
    rule_pred = [with_standards(p, sid) for p, sid in zip(default_pred, ids)]
    holistic_rule = [with_standards(p, sid) for p, sid in zip(holistic, ids)]

    loo_pred = []
    for k in range(len(ids)):
        rest = [j for j in range(len(ids)) if j != k]
        cut = fit_cutoffs([scores[j] for j in rest], [labels[j] for j in rest])
        loo_pred.append(G[grade_for(scores[k], cut)])
    final_cut = fit_cutoffs(scores, labels)

    def acc(pred):
        n = len(pred)
        return (sum(p == y for p, y in zip(pred, labels)) / n, sum(abs(p - y) <= 1 for p, y in zip(pred, labels)) / n)

    m = {
        "n": len(ids), "runs_per_class": min(len(v) for v in data.values()),
        "model": data[ids[0]][0]["model"], "ablation": data[ids[0]][0]["ablation"],
        "default": acc(default_pred), "loo": acc(loo_pred), "holistic": acc(holistic),
        "rule": acc(rule_pred), "holistic_rule": acc(holistic_rule),
        "spearman": spearman(scores, labels), "final_cutoffs": final_cut,
        "median_seconds": statistics.median(r["seconds"] for v in data.values() for r in v),
    }
    reps = [v for v in data.values() if len(v) > 1]
    if reps:
        m["consistent_grade"] = sum(len({r["grade"] for r in v}) == 1 for v in reps) / len(reps)
        m["score_sd"] = statistics.mean(statistics.pstdev([r["score"] for r in v]) for v in reps)

    lines = [f"### Run `{name}` — {m['model']}, ablation: {m['ablation']}",
             "",
             f"- Classes: {m['n']} (runs per class: {m['runs_per_class']}); median judge time {m['median_seconds']:.0f}s",
             f"- **Rank correlation (Spearman) of rubric score vs true grade: {m['spearman']:.2f}**",
             f"- Exact / within-one accuracy, default cut-offs: {m['default'][0]:.0%} / {m['default'][1]:.0%}",
             f"- Exact / within-one accuracy, **leave-one-out calibrated cut-offs: {m['loo'][0]:.0%} / {m['loo'][1]:.0%}**",
             f"- Exact / within-one accuracy of the judge's holistic grade: {m['holistic'][0]:.0%} / {m['holistic'][1]:.0%}",
             f"- **With the professional-standards rule (D14), default cut-offs: {m['rule'][0]:.0%} / {m['rule'][1]:.0%}**"
             f" (holistic grade + rule: {m['holistic_rule'][0]:.0%} / {m['holistic_rule'][1]:.0%})",
             "- Cut-offs fitted on all 10: " + ", ".join(f"{g} ≥ {c:.2f}" for c, g in m["final_cutoffs"])]
    if reps:
        lines.append(f"- Consistency: same grade on every repeat for {m['consistent_grade']:.0%} of classes; "
                     f"mean score SD {m['score_sd']:.2f}")
    lines += ["", "| Class | True | Score | Default | + standards rule | LOO-calibrated | Holistic |",
              "|---|---|---|---|---|---|---|"]
    for i, sid in enumerate(ids):
        lines.append(f"| {sid} | {GRADES[labels[i]]} | {scores[i]:.2f} | {GRADES[default_pred[i]]} | "
                     f"{GRADES[rule_pred[i]]} | {GRADES[loo_pred[i]]} | {GRADES[holistic[i]]} |")

    # which dimensions separate grades
    lines += ["", "Mean dimension score by true grade (which criteria separate the grades?):", "",
              "| Dimension | " + " | ".join(reversed(GRADES)) + " |", "|---" * 5 + "|"]
    for dim in DIMENSION_IDS:
        row = []
        for g in reversed(GRADES):
            vals = [d["score"] for i in ids if data[i][0]["label"] == g for r in data[i]
                    for d in r["judgement"]["dimensions"] if d["id"] == dim]
            row.append(f"{statistics.mean(vals):.1f}" if vals else "-")
        lines.append(f"| {dim} | " + " | ".join(row) + " |")
    return "\n".join(lines), m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--write", action="store_true", help="(re)write eval/RESULTS.md with these runs")
    args = ap.parse_args()
    sections = []
    for name in args.runs:
        text, _ = analyse(name)
        print(text, "\n")
        sections.append(text)
    if args.write:
        header = ("# Evaluation results\n\nGenerated by `scripts/analyze_eval.py` from `scripts/evaluate.py` runs on the "
                  "10 labelled sample classes (2 per folder; weak + quality issue = Poor). Anonymised: batch IDs only.\n"
                  "Each class is judged with reference statistics computed **without** that class (leave-one-out). "
                  "With 10 examples every number here has a wide error bar: one class = 10 percentage points.\n\n")
        RESULTS.write_text(header + "\n\n".join(sections) + "\n")
        print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
