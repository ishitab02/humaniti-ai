"""Cache transcript and visual results per class (data/cache, gitignored)."""

from __future__ import annotations

import json
from pathlib import Path

from class_quality import features as F
from class_quality.dataset import SampleClass
from class_quality.transcript import Transcript, load_vtt
from class_quality.visual import VisualSummary, analyse_video

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"


def load_class(s: SampleClass) -> tuple[Transcript, F.Features, VisualSummary | None]:
    t = load_vtt(s.vtt.read_text(encoding="utf-8", errors="ignore"))
    f = F.compute(t)
    CACHE.mkdir(parents=True, exist_ok=True)
    vpath = CACHE / f"{s.id}.visual.json"
    if vpath.exists():
        vis = VisualSummary(**json.loads(vpath.read_text()))
    elif s.mp4:
        vis, _ = analyse_video(s.mp4, t)
        vpath.write_text(json.dumps(vis.__dict__))
    else:
        vis = None
    return t, f, vis
