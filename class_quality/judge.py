"""LLM judge: rubric, signals and pseudonymised transcript in; scores with evidence out."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field

from . import rubric
from .features import Features
from .llm import LLM
from .privacy import build_redactor
from .transcript import Transcript, fmt_ts

Grade = Literal["Poor", "Average", "Good", "Excellent"]


def _trim(n: int) -> BeforeValidator:
    """Trim extra list items instead of failing (a retry resends the whole prompt)."""
    return BeforeValidator(lambda v: v[:n] if isinstance(v, list) else v)


class Evidence(BaseModel):
    timestamp: str = Field(description="MM:SS (or H:MM:SS) taken from the transcript, or 'signals' for a measured signal")
    observation: str = Field(description="What happens there; short quote in double quotes where useful")


class DimensionJudgement(BaseModel):
    id: Literal["rapport", "engagement", "energy", "flow", "closing", "setup"]
    score: int = Field(ge=1, le=4)
    evidence: Annotated[list[Evidence], _trim(4)] = Field(min_length=1, max_length=4)
    rationale: str = Field(description="One or two sentences tying the evidence to the anchor chosen")


class Judgement(BaseModel):
    session_type: Literal["group class", "one-to-one or trial class"]
    dimensions: list[DimensionJudgement] = Field(min_length=6, max_length=6)
    strengths: Annotated[list[str], _trim(4)] = Field(min_length=1, max_length=4)
    improvements: Annotated[list[str], _trim(4)] = Field(min_length=1, max_length=4)
    holistic_grade: Grade
    confidence: Literal["low", "medium", "high"]
    caveats: Annotated[list[str], _trim(4)] = Field(default_factory=list, max_length=4)


@dataclass
class Assessment:
    grade: str
    rubric_score: float
    holistic_grade: str
    confidence: str
    judgement: Judgement
    model: str
    signals_text: str
    limitations: list[str] = field(default_factory=list)
    unverified_evidence: int = 0
    standards_failures: list[str] = field(default_factory=list)  # D14


SYSTEM = """You are a senior academic quality reviewer at 8x8 ("Eight Times Eight"), an online chess academy \
for children. You review recorded Zoom classes and grade them Poor, Average, Good or Excellent, the way 8x8's \
own assessors do. Their written feedback rewards: rapport-building and a proper intro (time for new joiners to \
introduce themselves), engaging every child individually by name, energetic, pleasant and happy communication, \
homework and a proper conclusion, the teacher's camera on with face visible and well lit, and the branded 8x8 \
virtual background. Grades depend most on warmth, energy, rapport and individual engagement; procedural boxes \
(background, homework) are necessary but not sufficient.

Score each rubric dimension 1-4 against its anchors:

{rubric}
How to read the inputs:
- The transcript is Zoom's automatic speech-to-text. Mis-transcriptions (especially Malayalam/Hindi/Tamil \
code-mixing) are NOT evidence of unclear teaching.
- Names are pseudonymised. Speakers are "Teacher" and "Child 1..N" (one per Zoom participant). Inside \
speech, "[name]" marks a child's name being said (e.g. "Okay [name], your move" = the teacher called on a \
specific child) and "Child N" marks that participant being named. "Media" = audio from a video the teacher \
played on screen (topic videos are a positive when relevant).
- "--- N min of silence ---" marks gaps with no speech. Decide from context whether it is purposeful \
(children solving a puzzle or playing a practice game) or dead air.
- Measured signals are given with the typical values seen in classes of each grade in 8x8's labelled sample. \
Use them as evidence, not as a formula: a class can be an exception.
- Visual signals (camera, face, background) come from automated frame analysis and may be approximate.

{examples}
Rules:
- Every piece of evidence must cite a timestamp that appears in the transcript (or say 'signals' for a \
measured signal). Quote briefly. Be specific: "02:10 opens with 'last class we did forks' with no greeting" \
is useful; "the teacher could be more engaging" is not.
- The measured signals list detected events with timestamps (homework set, recap, next-class mention, \
camera off). Treat them as facts unless the transcript clearly contradicts them; e.g. if a homework mention \
is listed, homework WAS given.
- Read the whole class: cite evidence from the beginning, middle and end, not only the first minutes.
- Improvements must be concrete and actionable for this teacher, phrased like a coach.
- Refer to people only as Teacher / Child N / [name].
- Respond with a single JSON object matching the schema."""


def render_examples(examples: list[dict] | None) -> str:
    if not examples:
        return ""
    order = {"Excellent": 0, "Good": 1, "Average": 2, "Poor": 3}
    lines = ["How 8x8's assessors graded other classes. Calibrate your standards to theirs: an Excellent class "
             "can still lack homework or have small issues; a Poor class often still has some positives. What "
             "separates the grades is mostly rapport, individual engagement and warm, energetic interaction.", ""]
    def pct(v):
        return "n/a" if v is None else f"{v:.0%}"

    for k, e in enumerate(sorted(examples, key=lambda e: order[e["grade"]]), 1):
        sg = e.get("signals")
        if not sg:
            lines.append(f"- Example {k}, graded {e['grade']}: \"{e['comment']}\"")
            continue
        lines.append(
            f"- Example {k}, graded {e['grade']}: \"{e['comment']}\" Signals: teacher talk share "
            f"{pct(sg.get('teacher_talk_share'))}, teacher-to-child switches {sg.get('teacher_to_student_switches_per_min')}/min, "
            f"silences >30 s: {sg.get('dead_air_count')}, minutes to first recap: {sg.get('minutes_to_first_recap')}, "
            f"teacher face visible {pct(sg.get('teacher_face_visible_pct'))}, 8x8 background "
            f"{pct(sg.get('branded_background_pct'))}.")
    return "\n".join(lines) + "\n"


def render_transcript(t: Transcript, redact, aliases: dict[str, str], gap_s: float = 30.0) -> str:
    lines: list[str] = []
    cur_spk, cur_start, cur_text, cur_end = None, 0.0, [], 0.0
    prev_end = t.start

    def flush():
        if cur_spk is not None:
            lines.append(f"[{fmt_ts(cur_start)}] {aliases.get(cur_spk, 'Unknown')}: {redact(' '.join(cur_text))}")

    for s in t.segments:
        gap = s.start - prev_end
        if gap >= gap_s:
            flush()
            cur_spk = None
            lines.append(f"--- {gap / 60:.1f} min of silence ---")
        if s.speaker == cur_spk and s.start - cur_end < 2.0:
            cur_text.append(s.text)
            cur_end = s.end
        else:
            flush()
            cur_spk, cur_start, cur_text, cur_end = s.speaker, s.start, [s.text], s.end
        prev_end = max(prev_end, s.end)
    flush()
    return "\n".join(lines)


REFERENCE_METRICS = [
    ("speech_coverage", "share of class time with speech or media audible"),
    ("dead_air_count", "silences longer than 30 s"),
    ("teacher_talk_share", "teacher's share of all words spoken by teacher+children"),
    ("teacher_to_student_switches_per_min", "teacher-to-child turn switches per minute"),
    ("n_students_spoke", "children who spoke (5+ words)"),
    ("name_addresses_per_min", "teacher utterances addressing a child by name, per minute"),
    ("minutes_to_first_recap", "minutes from teacher's first words to first 'last class / revision' mention"),
    ("media_min", "minutes of teaching video / shared audio"),
    ("teacher_face_visible_pct", "share of teacher-speaking frames with a face visible"),
    ("branded_background_pct", "share of teacher-speaking frames with the 8x8 logo/background"),
]


# unreliable without Zoom speaker names, so hidden for speech-to-text transcripts
ROLE_DEPENDENT = {"teacher_talk_share", "teacher_to_student_switches_per_min", "n_students_spoke",
                  "name_addresses_per_min"}


def render_signals(f: Features, redact, reference: dict | None, visual=None, roles_known: bool = True) -> str:
    out = ["Measured signals (this class | typical Excellent / Good / Average / Poor in 8x8's labelled sample):"]
    d = f.to_dict() | (visual.to_dict() if visual else {})
    for key, desc in REFERENCE_METRICS:
        if key not in d or (not roles_known and key in ROLE_DEPENDENT):
            continue
        val = d.get(key)
        ref = ""
        if reference:
            ref = " | " + " / ".join(str(reference.get(g, {}).get(key, "?")) for g in
                                      ["Excellent", "Good", "Average", "Poor"])
        out.append(f"- {desc}: {val if val is not None else 'none'}{ref}")
    if roles_known:
        out.append(f"- class length analysed: {f.span_min} min; children who spoke: {f.n_students_spoke}, "
                   f"of whom the teacher addressed {len(f.students_named_by_teacher)} by name; teacher speaking "
                   f"rate {f.teacher_speaking_rate_wpm} words/min")
    else:
        out.append(f"- class length analysed: {f.span_min} min. SPEAKER ROLES ARE UNKNOWN (automatic "
                   "transcription without speaker names), so talk share and turn-taking metrics are withheld. "
                   "Judge interaction from what is said: questions to children, their answers, names called.")

    def hits(label: str, hs: list) -> None:
        if hs:
            out.append(f"- {label}: " + "; ".join(f"[{h['t']}] \"{redact(h['text'])}\"" for h in hs[:4]))
        else:
            out.append(f"- {label}: none detected")

    hits("homework mentions", d["homework"])
    hits("opening rapport phrases (first 5 min)", d["opening_rapport"])
    hits("closing recap phrases (last 5 min)", d["closing_summary"])
    hits("next-class mentions (last 5 min)", d["closing_next_class"])
    hits("audio/video problem mentions", d["av_issue_mentions"])
    if d["dead_air_examples"]:
        out.append("- longest silences: " + "; ".join(
            f"[{e['at']}] {e['seconds']}s after \"{redact(e['said_before'])}\"" for e in d["dead_air_examples"][:4]))
    if visual is not None:
        out.append("\nVisual signals (automated, local frame analysis):\n" + visual.to_text())
    return "\n".join(out)


_TS = re.compile(r"^(\d+:)?\d{1,2}:\d{2}$")


def _ts_seconds(ts: str) -> float | None:
    if not _TS.match(ts.strip()):
        return None
    parts = [int(p) for p in ts.strip().split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


def _ts_ok(ts: str, t: Transcript) -> bool:
    """Every MM:SS in the label (single, range or list) falls inside the class; signal labels pass."""
    found = re.findall(r"\b(?:\d+:)?\d{1,2}:\d{2}\b", ts)
    if not found:
        return "signal" in ts.lower() or "summary" in ts.lower()
    return all(t.start - 60 <= _ts_seconds(x) <= t.end + 60 for x in found)


def assess(t: Transcript, f: Features, llm: LLM, reference: dict | None = None,
           visual=None, extra_limitations: list[str] | None = None, include_signals: bool = True,
           examples: list[dict] | None = None) -> Assessment:
    """Judge one class. include_signals=False and examples are for evaluation experiments."""
    aliases, redact = build_redactor(t)
    signals = (render_signals(f, redact, reference, visual, roles_known=t.source == "vtt")
               if include_signals else "")
    transcript = render_transcript(t, redact, aliases)
    user = (f"{signals}\n\nTranscript ({t.source}, {f.span_min} min):\n{transcript}\n\n"
            "Assess this class. Return the JSON object.")
    system = SYSTEM.format(rubric=rubric.rubric_text(), examples=render_examples(examples))
    j = llm.json(system, user, Judgement)

    # flag timestamps outside the class
    unverified = 0
    for dim in j.dimensions:
        for ev in dim.evidence:
            if not _ts_ok(ev.timestamp, t):
                unverified += 1
                ev.observation += " (timestamp could not be verified)"

    scores = {d.id: d.score for d in j.dimensions}
    score = rubric.weighted_score(scores)
    grade = rubric.grade_for(score)
    failures = rubric.standards_failures(visual.to_dict() if visual is not None else None)

    limitations = list(extra_limitations or [])
    gap = abs(rubric.GRADES.index(grade) - rubric.GRADES.index(j.holistic_grade))
    conf_levels = ["low", "medium", "high"]
    conf = conf_levels.index(j.confidence)
    if gap == 1:
        conf = min(conf, 1)
    elif gap >= 2:
        conf = 0
        limitations.append(f"Rubric-based grade ({grade}) and the reviewer's overall impression "
                           f"({j.holistic_grade}) disagree; treat this result with caution.")
    if t.source == "asr":
        conf = min(conf, 1)
        limitations.append("No Zoom transcript supplied: speech was transcribed automatically and speaker roles "
                           "were inferred, so interaction metrics are approximate.")
    if j.session_type != "group class":
        conf = min(conf, 1)
        limitations.append("This looks like a one-to-one or trial class; the reference grades come from group "
                           "classes, so engagement metrics are not directly comparable.")
    if unverified:
        limitations.append(f"{unverified} cited timestamp(s) could not be matched to the recording.")
    if failures:
        grade = "Poor"

    return Assessment(grade=grade, rubric_score=round(score, 2), holistic_grade=j.holistic_grade,
                      confidence=conf_levels[conf], judgement=j, model=llm.label, signals_text=signals,
                      limitations=limitations, unverified_evidence=unverified, standards_failures=failures)
