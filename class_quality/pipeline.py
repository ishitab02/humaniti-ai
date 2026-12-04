"""Run the full assessment for one recording."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import features as F
from . import ingest, visual
from .asr import transcribe
from .judge import Assessment, assess
from .llm import LLM
from .reference import load as load_reference
from .transcript import Transcript, load_vtt

log = logging.getLogger(__name__)
Progress = Callable[[float, str], None]


@dataclass
class Result:
    assessment: Assessment
    features: F.Features
    visual: visual.VisualSummary | None
    transcript: Transcript
    duration_min: float | None


def run(video: Path | None, vtt_text: str | None, llm: LLM, workdir: Path,
        reference: dict | None = None, progress: Progress | None = None,
        use_visual: bool = True) -> Result:
    step = progress or (lambda f, m: log.info("%3.0f%% %s", f * 100, m))
    if video is None and not vtt_text:
        raise ValueError("Please provide a recording (upload or link) and/or its Zoom transcript.")
    limitations: list[str] = []

    info = None
    if video is not None:
        ingest.require_ffmpeg()
        step(0.02, "Reading the recording")
        info = ingest.probe(video)
        if not info.has_audio and not vtt_text:
            raise ValueError("This recording has no audio track, so it cannot be assessed without a transcript.")

    # 1. transcript
    if vtt_text:
        step(0.05, "Parsing the Zoom transcript")
        transcript = load_vtt(vtt_text)
    else:
        step(0.05, "Transcribing speech (no Zoom transcript provided; this takes a few minutes)")
        wav = ingest.extract_audio(video, workdir)
        transcript = transcribe(wav, workdir=workdir)
    if transcript.span < 5 * 60:
        limitations.append("Less than 5 minutes of speech found; the assessment may not be representative.")

    # 2. measured signals
    step(0.30, "Measuring interaction, timing and structure")
    feats = F.compute(transcript)

    # 3. visual signals
    vis = None
    if video is not None and use_visual and info and info.has_video:
        step(0.35, "Checking camera, face and 8x8 background in sampled frames")
        vis, _ = visual.analyse_video(video, transcript,
                                      progress=lambda f: step(0.35 + 0.25 * f, "Analysing video frames"))
    elif video is None:
        limitations.append("No video supplied: camera/background could not be checked, so 'setup' is judged "
                           "from the transcript only.")

    # 4. judge
    step(0.62, f"Assessing the class with {llm.label} (about a minute)")
    a = assess(transcript, feats, llm, reference=reference if reference is not None else load_reference(),
               visual=vis, extra_limitations=limitations)
    step(1.0, "Done")
    return Result(a, feats, vis, transcript, round(info.duration_s / 60, 1) if info else None)
