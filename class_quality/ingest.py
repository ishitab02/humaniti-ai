"""Download, probe and extract audio with ffmpeg."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import requests

MAX_DOWNLOAD_BYTES = 2 * 1024**3


@dataclass
class MediaInfo:
    duration_s: float
    width: int | None
    height: int | None
    has_audio: bool
    has_video: bool


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise RuntimeError(f"{tool} is not installed or not on PATH.")


def probe(path: str | Path) -> MediaInfo:
    out = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams",
                          str(path)], capture_output=True, text=True)
    if out.returncode != 0 or not out.stdout.strip():
        raise ValueError("This file could not be read as a video/audio recording.")
    d = json.loads(out.stdout)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), None)
    a = next((s for s in d.get("streams", []) if s.get("codec_type") == "audio"), None)
    return MediaInfo(float(d.get("format", {}).get("duration", 0) or 0), v and v.get("width"),
                     v and v.get("height"), a is not None, v is not None)


def extract_audio(video: str | Path, out_dir: str | Path, sr: int = 16000) -> Path:
    """Mono 16 kHz WAV."""
    out = Path(out_dir) / "audio.wav"
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vn", "-ac", "1", "-ar", str(sr),
                        "-c:a", "pcm_s16le", str(out)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Could not extract audio: {r.stderr[-300:]}")
    return out


def compress_audio_for_api(wav: str | Path, out_dir: str | Path, kbps: int = 24) -> Path:
    """Small Opus file for speech-to-text APIs (25 MB limit; 90 min is ~16 MB)."""
    out = Path(out_dir) / "audio.ogg"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "libopus", "-b:a", f"{kbps}k",
                    str(out)], check=True)
    return out


_GDRIVE = re.compile(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?(?:export=download&)?id=)([\w-]{20,})")


def download(url: str, out_dir: str | Path) -> Path:
    """Download from a direct URL or a Google Drive link."""
    out_dir = Path(out_dir)
    m = _GDRIVE.search(url)
    if m:
        import gdown

        target = out_dir / "recording.mp4"
        got = gdown.download(id=m.group(1), output=str(target), quiet=True)
        if not got or not target.exists():
            raise ValueError("Could not download from Google Drive. Is the link shared as 'Anyone with the link'?")
        return target
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("Please paste a full http(s) link.")
    target = out_dir / "recording.mp4"
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            size = 0
            with open(target, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    size += len(chunk)
                    if size > MAX_DOWNLOAD_BYTES:
                        raise ValueError("Recording is larger than 2 GB.")
                    f.write(chunk)
    except requests.RequestException as e:
        raise ValueError(f"Could not download the recording from that link ({type(e).__name__}). Check that it "
                         "is a direct, publicly accessible link, or upload the file instead.") from e
    return target


def workdir() -> tempfile.TemporaryDirectory:
    """Temporary folder, deleted after each request."""
    return tempfile.TemporaryDirectory(prefix="class_quality_")
