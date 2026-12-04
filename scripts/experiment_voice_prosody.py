"""Experiment: does pitch or loudness variation track "energy"? It didn't (D10), so the app doesn't use it.

uv run python scripts/experiment_voice_prosody.py
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np

from class_quality.transcript import Transcript

SR = 16000


@dataclass
class VoiceFeatures:
    utterances_analysed: int
    pitch_variation_semitones: float | None
    loudness_range_db: float | None
    speaking_rate_wpm: float | None

    def to_text(self) -> str:
        if not self.utterances_analysed:
            return "- Voice: not enough clear teacher speech to analyse."
        return (f"- Teacher voice ({self.utterances_analysed} utterances): pitch variation "
                f"{self.pitch_variation_semitones} semitones (higher = more expressive, lower = monotone); "
                f"loudness range {self.loudness_range_db} dB; speaking rate {self.speaking_rate_wpm} words/min.")

    def to_dict(self) -> dict:
        return asdict(self)


def analyse(wav: str | Path, t: Transcript, max_utterances: int = 150) -> VoiceFeatures:
    y, sr = librosa.load(str(wav), sr=SR, mono=True)
    teacher = [s for s in t.segments if s.role == "teacher" and s.duration >= 1.5]
    if len(teacher) > max_utterances:
        idx = np.linspace(0, len(teacher) - 1, max_utterances).astype(int)
        teacher = [teacher[i] for i in idx]

    pitch_sd, loud_rng = [], []
    for s in teacher:
        a, b = int(s.start * sr), int(min(s.end, len(y) / sr) * sr)
        clip = y[a:b]
        if len(clip) < sr:
            continue
        f0 = librosa.yin(clip, fmin=70, fmax=500, sr=sr, frame_length=1024)
        rms = librosa.feature.rms(y=clip, frame_length=1024, hop_length=256)[0]
        voiced = f0[(f0 > 75) & (f0 < 480)]
        if len(voiced) > 10:
            semis = 12 * np.log2(voiced / np.median(voiced))
            pitch_sd.append(float(np.std(semis)))
        db = 20 * np.log10(rms[rms > 1e-4]) if np.any(rms > 1e-4) else np.array([])
        if len(db) > 10:
            loud_rng.append(float(np.percentile(db, 90) - np.percentile(db, 10)))

    all_teacher = [s for s in t.segments if s.role == "teacher"]
    secs = sum(s.duration for s in all_teacher)
    wpm = round(sum(s.words for s in all_teacher) / (secs / 60), 0) if secs > 30 else None
    return VoiceFeatures(
        utterances_analysed=len(pitch_sd),
        pitch_variation_semitones=round(float(np.median(pitch_sd)), 2) if pitch_sd else None,
        loudness_range_db=round(float(np.median(loud_rng)), 1) if loud_rng else None,
        speaking_rate_wpm=wpm,
    )


if __name__ == "__main__":
    import tempfile

    from class_quality.dataset import iter_samples
    from class_quality.ingest import extract_audio
    from class_quality.transcript import load_vtt

    for sample in iter_samples():
        tr = load_vtt(sample.vtt.read_text(errors="ignore"))
        with tempfile.TemporaryDirectory() as d:
            v = analyse(extract_audio(sample.mp4, d), tr)
        print(f"{sample.grade:9s} {sample.id:22s} pitchSD={v.pitch_variation_semitones} "
              f"loudRange={v.loudness_range_db} wpm={v.speaking_rate_wpm}")
