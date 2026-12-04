"""Signals computed from the transcript. Keywords are matched on teacher speech only."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from .privacy import build_redactor, count_name_addresses
from .transcript import Segment, Transcript, fmt_ts

DEAD_AIR_SECONDS = 30.0
OPENING_WINDOW = 5 * 60  # first 5 minutes of the teacher's speech
CLOSING_WINDOW = 5 * 60  # last 5 minutes of the class

PATTERNS: dict[str, re.Pattern[str]] = {
    "greeting": re.compile(r"\b(hello|hi|hey|good (morning|afternoon|evening)|welcome)\b", re.I),
    "rapport": re.compile(
        r"how are you|how was (your|the) (day|week|school)|what did you do|your name|introduce|"
        r"tell (me|us) about yourself|how old are you|which (class|grade|school)",
        re.I,
    ),
    "recap": re.compile(r"last class|previous (class|session|lesson)|yesterday|revis(e|ion)|remember", re.I),
    "homework": re.compile(r"home ?work|\bhw\b|assignment|worksheet|practice (this|at home|before)", re.I),
    "next_class": re.compile(r"next (class|session|week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)", re.I),
    "farewell": re.compile(r"\b(bye|see you|good night|take care)\b", re.I),
    "summary": re.compile(r"today we (learn|learned|learnt|saw|did|discussed|covered)|what did we learn|to summari[sz]e", re.I),
    "praise": re.compile(
        r"\b(very good|good job|well done|excellent|great|super|awesome|brilliant|perfect|nice|correct|amazing)\b", re.I
    ),
    "camera": re.compile(r"camera|video (on|off)|can you see me|am i visible", re.I),
    "av_issue": re.compile(
        r"can you hear me|you('| a)re (on )?mute|not audible|can't hear|cannot hear|network|lag|disconnect|"
        r"your voice is (breaking|not)",
        re.I,
    ),
}

# device names, not children
_GENERIC_NAME = re.compile(r"iphone|ipad|android|galaxy|user|admin|guest|^hp$|laptop|desktop|phone", re.I)


@dataclass
class Hit:
    t: str  # timestamp "MM:SS"
    text: str


@dataclass
class Features:
    # timing
    recording_offset_min: float  # minutes before the first word
    span_min: float
    speech_coverage: float  # share of the span with anyone (or media) audible
    dead_air_count: int
    dead_air_total_min: float
    longest_gap_s: float
    dead_air_examples: list[dict] = field(default_factory=list)  # with what was said before
    media_min: float = 0.0
    # interaction
    teacher_talk_share: float = 0.0  # teacher words / (teacher + student words)
    teacher_to_student_switches_per_min: float = 0.0
    n_students_spoke: int = 0
    students_spoke: dict[str, int] = field(default_factory=dict)  # name -> words
    top_student_share: float = 0.0  # share of student words from the most talkative child
    students_named_by_teacher: list[str] = field(default_factory=list)
    name_addresses_per_min: float = 0.0
    teacher_questions_per_min: float = 0.0
    mean_student_turn_words: float = 0.0
    teacher_speaking_rate_wpm: float | None = None
    # structure
    opening_greeting: list[Hit] = field(default_factory=list)
    opening_rapport: list[Hit] = field(default_factory=list)
    opening_recap: list[Hit] = field(default_factory=list)
    minutes_to_first_recap: float | None = None
    homework: list[Hit] = field(default_factory=list)
    closing_summary: list[Hit] = field(default_factory=list)
    closing_next_class: list[Hit] = field(default_factory=list)
    closing_farewell: list[Hit] = field(default_factory=list)
    praise_per_min: float = 0.0
    camera_mentions: list[Hit] = field(default_factory=list)
    av_issue_mentions: list[Hit] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _union_seconds(segs: list[Segment]) -> float:
    total, cur_s, cur_e = 0.0, None, None
    for s in sorted(segs, key=lambda x: x.start):
        if cur_e is None or s.start > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s.start, s.end
        else:
            cur_e = max(cur_e, s.end)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def _hits(segs: list[Segment], pat: re.Pattern[str], limit: int = 6) -> list[Hit]:
    out = [Hit(fmt_ts(s.start), s.text[:140]) for s in segs if pat.search(s.text)]
    return out[:limit]


def _first_token(name: str) -> str | None:
    tok = re.sub(r"[^A-Za-z ]", " ", name).split()
    if not tok or _GENERIC_NAME.search(name):
        return None
    first = tok[0]
    return first if len(first) >= 3 else None


def _wpm(segs: list[Segment]) -> float | None:
    secs = sum(s.duration for s in segs)
    return round(sum(s.words for s in segs) / (secs / 60)) if secs > 30 else None


def compute(t: Transcript) -> Features:
    segs = t.segments
    teacher = t.by_role("teacher")
    students = t.by_role("student")
    span = max(t.span, 1.0)
    span_min = span / 60

    # --- timing ---
    gaps = []
    ordered = sorted(segs, key=lambda s: s.start)
    running_end = ordered[0].end
    last_seg = ordered[0]
    for s in ordered[1:]:
        if s.start - running_end > DEAD_AIR_SECONDS:
            gaps.append((running_end, s.start, last_seg))
        if s.end >= running_end:
            running_end, last_seg = s.end, s
    gaps.sort(key=lambda g: g[1] - g[0], reverse=True)
    examples = [
        {
            "at": fmt_ts(a),
            "seconds": round(b - a),
            "said_before": (prev.text[:120] if prev.role == "teacher" else f"[{prev.role}] {prev.text[:100]}"),
        }
        for a, b, prev in gaps[:5]
    ]

    # --- interaction ---
    t_words = sum(s.words for s in teacher)
    s_words_by: dict[str, int] = {}
    for s in students:
        s_words_by[s.speaker] = s_words_by.get(s.speaker, 0) + s.words
    s_words = sum(s_words_by.values())
    spoke = {k: v for k, v in sorted(s_words_by.items(), key=lambda kv: -kv[1]) if v >= 5}
    speaking = [s for s in segs if s.role in ("teacher", "student")]
    switches = sum(1 for a, b in zip(speaking, speaking[1:]) if a.role == "teacher" and b.role == "student")

    named = []
    teacher_text = " ".join(s.text for s in teacher).casefold()
    for name in spoke:
        tok = _first_token(name)
        if tok and re.search(rf"\b{re.escape(tok.casefold())}", teacher_text):
            named.append(name)

    # --- structure ---
    t0 = teacher[0].start if teacher else t.start
    opening = [s for s in teacher if s.start - t0 <= OPENING_WINDOW]
    closing = [s for s in teacher if t.end - s.start <= CLOSING_WINDOW]
    recap_all = [s for s in teacher if PATTERNS["recap"].search(s.text)]

    return Features(
        recording_offset_min=round(t.start / 60, 1),
        span_min=round(span_min, 1),
        speech_coverage=round(_union_seconds(segs) / span, 2),
        dead_air_count=len(gaps),
        dead_air_total_min=round(sum(b - a for a, b, _ in gaps) / 60, 1),
        longest_gap_s=round(max((b - a for a, b, _ in gaps), default=0.0)),
        dead_air_examples=examples,
        media_min=round(_union_seconds(t.by_role("media")) / 60, 1),
        teacher_talk_share=round(t_words / max(t_words + s_words, 1), 2),
        teacher_to_student_switches_per_min=round(switches / span_min, 2),
        n_students_spoke=len(spoke),
        students_spoke=spoke,
        top_student_share=round(max(spoke.values(), default=0) / max(s_words, 1), 2),
        students_named_by_teacher=named,
        name_addresses_per_min=round(count_name_addresses(t, build_redactor(t)[1]) / span_min, 2),
        teacher_questions_per_min=round(sum(s.text.count("?") for s in teacher) / span_min, 2),
        mean_student_turn_words=round(s_words / max(len(students), 1), 1),
        teacher_speaking_rate_wpm=_wpm(teacher),
        opening_greeting=_hits(opening, PATTERNS["greeting"], 3),
        opening_rapport=_hits(opening, PATTERNS["rapport"]),
        opening_recap=_hits(opening, PATTERNS["recap"], 3),
        minutes_to_first_recap=round((recap_all[0].start - t0) / 60, 1) if recap_all else None,
        homework=_hits(teacher, PATTERNS["homework"]),
        closing_summary=_hits(closing, PATTERNS["summary"], 3),
        closing_next_class=_hits(closing, PATTERNS["next_class"], 3),
        closing_farewell=_hits(closing, PATTERNS["farewell"], 2),
        praise_per_min=round(sum(1 for s in teacher if PATTERNS["praise"].search(s.text)) / span_min, 2),
        camera_mentions=_hits(teacher, PATTERNS["camera"]),
        av_issue_mentions=_hits(teacher, PATTERNS["av_issue"]),
    )
