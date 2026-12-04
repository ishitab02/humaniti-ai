"""Zoom VTT parsing and speaker roles.

Cues look like "Name: text". "Audio shared by X" is a shared video, tagged as media.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

Role = Literal["teacher", "student", "media", "unknown"]

_TS = re.compile(
    r"(?P<h1>\d+):(?P<m1>\d{2}):(?P<s1>\d{2})[.,](?P<ms1>\d{3})\s*-->\s*"
    r"(?P<h2>\d+):(?P<m2>\d{2}):(?P<s2>\d{2})[.,](?P<ms2>\d{3})"
)
# names can contain dots and '@', so split on the first ": "
_SPEAKER = re.compile(r"^(?P<name>[^:]{1,60}?):\s+(?P<text>.*)$")
_MEDIA = re.compile(r"^audio shared by\b", re.I)


@dataclass
class Segment:
    start: float  # seconds
    end: float
    speaker: str
    text: str
    role: Role = "unknown"

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def words(self) -> int:
        return len(self.text.split())


@dataclass
class Transcript:
    segments: list[Segment]
    source: Literal["vtt", "asr"]
    teacher: str | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.segments[0].start if self.segments else 0.0

    @property
    def end(self) -> float:
        return self.segments[-1].end if self.segments else 0.0

    @property
    def span(self) -> float:
        return self.end - self.start

    def by_role(self, role: Role) -> list[Segment]:
        return [s for s in self.segments if s.role == role]

    def students(self) -> list[str]:
        return sorted({s.speaker for s in self.segments if s.role == "student"})


def _secs(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def fmt_ts(seconds: float) -> str:
    """Seconds → 'MM:SS' (or 'H:MM:SS' past an hour)."""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def normalise_speaker(name: str) -> str:
    """Collapse extra whitespace."""
    return re.sub(r"\s+", " ", name).strip()


def parse_vtt(text: str) -> list[Segment]:
    """Parse WebVTT into segments."""
    segments: list[Segment] = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    while i < len(lines):
        m = _TS.search(lines[i])
        if not m:
            i += 1
            continue
        g = m.groupdict()
        start = _secs(g["h1"], g["m1"], g["s1"], g["ms1"])
        end = _secs(g["h2"], g["m2"], g["s2"], g["ms2"])
        i += 1
        body: list[str] = []
        while i < len(lines) and lines[i].strip() and not _TS.search(lines[i]):
            body.append(lines[i].strip())
            i += 1
        if not body:
            continue
        # drop the next cue's id when a blank line is missing
        if len(body) > 1 and body[-1].isdigit():
            body.pop()
        raw = " ".join(body)
        sm = _SPEAKER.match(raw)
        speaker, said = (sm["name"], sm["text"]) if sm else ("Unknown", raw)
        segments.append(Segment(start, end, normalise_speaker(speaker), said.strip()))
    segments.sort(key=lambda s: s.start)
    return segments


def assign_roles(segments: list[Segment]) -> str | None:
    """Tag roles in place and return the teacher's name (the speaker with the most words)."""
    words: Counter[str] = Counter()
    for s in segments:
        if _MEDIA.match(s.speaker):
            s.role = "media"
        else:
            words[s.speaker.casefold()] += s.words
    if not words:
        return None
    teacher_key = words.most_common(1)[0][0]
    teacher_name = None
    for s in segments:
        if s.role == "media":
            continue
        if s.speaker.casefold() == teacher_key:
            s.role = "teacher"
            teacher_name = s.speaker
        elif s.speaker == "Unknown":
            s.role = "unknown"
        else:
            s.role = "student"
    return teacher_name


def load_vtt(text: str) -> Transcript:
    segs = parse_vtt(text)
    if not segs:
        raise ValueError("No transcript cues found — is this a WebVTT (.vtt) file?")
    teacher = assign_roles(segs)
    t = Transcript(segs, source="vtt", teacher=teacher)
    if any(s.role == "media" for s in segs):
        t.notes.append("Shared-screen audio (e.g. a teaching video) detected and treated as media, not teacher speech.")
    return t
