"""Find the sample recordings locally. Set CLASS_QUALITY_DATA_DIR to the unzipped folder."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

GRADES = ["Poor", "Average", "Good", "Excellent"]

# folder -> grade (D6)
FOLDER_GRADE = {
    "excellent": "Excellent",
    "good": "Good",
    "average": "Average",
    "weak": "Poor",
    "quality issue": "Poor",
}

DEFAULT_ROOT = Path(os.environ.get("CLASS_QUALITY_DATA_DIR", Path(__file__).resolve().parents[1] / "class recordings"))


@dataclass(frozen=True)
class SampleClass:
    id: str  # e.g. "good-B435"
    batch: str
    folder: str
    grade: str | None  # None for demos
    vtt: Path | None
    mp4: Path | None


def _batch(name: str) -> str | None:
    m = re.match(r"\s*(B\d+)", name, re.I)
    return m.group(1).upper() if m else None


def iter_samples(root: Path = DEFAULT_ROOT, include_demo: bool = False) -> list[SampleClass]:
    out: list[SampleClass] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        key = folder.name.strip().lower()
        if key == "demo":
            if include_demo:
                for mp4 in sorted(folder.glob("*.mp4")):
                    lang = "malayalam" if "malayalam" in mp4.name.lower() else "english"
                    vtt = next((v for v in folder.glob("*.vtt") if lang in v.name.lower()), None)
                    out.append(SampleClass(f"demo-{lang}", f"demo-{lang}", "demo", None, vtt, mp4))
            continue
        if key not in FOLDER_GRADE:
            continue
        vtts = {_batch(v.name): v for v in folder.glob("*.vtt")}
        mp4s = {_batch(v.name): v for v in folder.glob("*.mp4")}
        for batch in sorted(set(vtts) | set(mp4s)):
            slug = key.replace(" ", "_")
            out.append(SampleClass(f"{slug}-{batch}", batch, key, FOLDER_GRADE[key], vtts.get(batch), mp4s.get(batch)))
    return out
