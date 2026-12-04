"""Speech-to-text when there's no Zoom transcript (D3). ASR_PROVIDER: groq | mlx | faster-whisper | openai."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from .ingest import compress_audio_for_api
from .transcript import Segment, Transcript

log = logging.getLogger(__name__)
API_LIMIT_BYTES = 25 * 1024 * 1024


def transcribe(wav: Path, provider: str | None = None, workdir: Path | None = None) -> Transcript:
    provider = (provider or os.getenv("ASR_PROVIDER", "mlx")).lower()
    if provider == "none":
        raise RuntimeError("No transcript was uploaded and speech-to-text is disabled on this server. "
                           "Please also upload the Zoom transcript (.vtt).")
    if provider == "mlx":
        raw = _mlx(wav)
    elif provider == "faster-whisper":
        raw = _faster_whisper(wav)
    elif provider in ("openai", "groq"):
        raw = _api(wav, provider, workdir or wav.parent)
    else:
        raise ValueError(f"Unknown ASR_PROVIDER {provider!r}")
    segs = [Segment(float(s["start"]), float(s["end"]), "Speaker", s["text"].strip()) for s in raw
            if s["text"].strip()]
    if not segs:
        raise RuntimeError("Speech-to-text found no speech in this recording.")
    infer_roles(segs)
    t = Transcript(segs, source="asr", teacher="Teacher")
    t.notes.append(f"Transcribed automatically ({provider}); speaker roles inferred heuristically.")
    return t


def infer_roles(segs: list[Segment]) -> None:
    """Guess roles: a short reply right after a question is a child, the rest is the teacher."""
    prev = None
    for s in segs:
        s.role = "student" if prev is not None and prev.text.rstrip().endswith("?") and s.words <= 6 else "teacher"
        s.speaker = "Child" if s.role == "student" else "Teacher"
        prev = s


def _mlx(wav: Path) -> list[dict]:
    import mlx_whisper

    model = os.getenv("MLX_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")
    return mlx_whisper.transcribe(str(wav), path_or_hf_repo=model, condition_on_previous_text=False)["segments"]


def _faster_whisper(wav: Path) -> list[dict]:
    from faster_whisper import WhisperModel

    model = WhisperModel(os.getenv("FW_MODEL", "small"), device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(wav), vad_filter=True)
    return [{"start": s.start, "end": s.end, "text": s.text} for s in segments]


def _api(wav: Path, provider: str, workdir: Path) -> list[dict]:
    from openai import OpenAI

    if provider == "groq":
        client = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1")
        model = os.getenv("ASR_MODEL", "whisper-large-v3-turbo")
    else:
        client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        model = os.getenv("ASR_MODEL", "whisper-1")
    small = compress_audio_for_api(wav, workdir)
    if small.stat().st_size > API_LIMIT_BYTES:
        raise RuntimeError("Recording is too long for the speech-to-text API limit; please upload the .vtt.")
    with open(small, "rb") as f:
        resp = client.audio.transcriptions.create(model=model, file=f, response_format="verbose_json",
                                                  timestamp_granularities=["segment"])
    return [{"start": s.start, "end": s.end, "text": s.text} for s in resp.segments]
