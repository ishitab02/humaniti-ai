"""Typical signal values per grade (medians from the sample, built by scripts/build_reference.py)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .judge import REFERENCE_METRICS
from .rubric import GRADES

REFERENCE_PATH = Path(__file__).with_name("reference.json")
# assessor comments are confidential: local only, used by evaluation scripts (D12)
_CALIBRATION_DIR = Path(__file__).resolve().parents[1] / "data" / "calibration"
EXAMPLES_PATH = _CALIBRATION_DIR / "calibration_examples.json"
COMMENTS_PATH = _CALIBRATION_DIR / "assessor_examples.json"
EXAMPLE_SIGNALS = ["teacher_talk_share", "teacher_to_student_switches_per_min", "dead_air_count",
                   "minutes_to_first_recap", "teacher_face_visible_pct", "branded_background_pct"]


def aggregate(rows: list[tuple[str, dict]]) -> dict:
    """Median of each metric per grade."""
    keys = [k for k, _ in REFERENCE_METRICS]
    out: dict[str, dict] = {}
    for g in GRADES:
        vals = [m for grade, m in rows if grade == g]
        if not vals:
            continue
        out[g] = {}
        for k in keys:
            xs = [v[k] for v in vals if v.get(k) is not None]
            if xs:
                med = statistics.median(xs)
                out[g][k] = round(med, 2) if isinstance(med, float) else med
        out[g]["n"] = len(vals)
    return out


def load() -> dict | None:
    return json.loads(REFERENCE_PATH.read_text()) if REFERENCE_PATH.exists() else None


def load_examples(exclude: str | None = None) -> list[dict]:
    """Assessor examples, optionally leaving one class out."""
    if not EXAMPLES_PATH.exists():
        return []
    ex = json.loads(EXAMPLES_PATH.read_text())
    return [e for e in ex if e["id"] != exclude]
