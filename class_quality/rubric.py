"""Rubric built from 8x8's assessor feedback: six dimensions, each scored 1-4."""

from __future__ import annotations

from dataclasses import dataclass

GRADES = ["Poor", "Average", "Good", "Excellent"]


@dataclass(frozen=True)
class Dimension:
    id: str
    name: str
    looks_for: str
    anchors: dict[int, str]
    weight: float


DIMENSIONS: list[Dimension] = [
    Dimension(
        id="rapport",
        name="Opening & rapport",
        looks_for=(
            "A warm start before teaching: greets children individually, chats with them, gives new joiners "
            "time to introduce themselves. Assessors criticise teachers who 'directly go to revision of the "
            "previous class without proper rapport building'."
        ),
        anchors={
            1: "No greeting or rapport; jumps straight into content or revision.",
            2: "Brief generic hello, then straight into revision; new joiners not introduced.",
            3: "Greets children by name and has some personal exchange before teaching.",
            4: "Deliberate rapport-building: personal check-ins, introductions for new joiners, children "
               "clearly comfortable before the lesson starts.",
        },
        weight=0.20,
    ),
    Dimension(
        id="engagement",
        name="Individual engagement & inclusion",
        looks_for=(
            "Calls on children individually by name, asks each child questions, considers everyone in the "
            "class (not just the most vocal child), children talk a meaningful share of the time."
        ),
        anchors={
            1: "Lecture-style; children rarely speak; questions are rhetorical or to nobody in particular.",
            2: "Some questions, but answered by one or two children; quieter children left out.",
            3: "Regularly asks named children; most children contribute.",
            4: "Constant back-and-forth; every child is drawn in individually and repeatedly; children "
               "explain their thinking.",
        },
        weight=0.25,
    ),
    Dimension(
        id="energy",
        name="Energy & warmth",
        looks_for=(
            "Energetic, pleasant, happy communication suited to children: enthusiasm, encouragement that is "
            "specific, patience, humour. Assessors repeatedly ask for 'more energetic and pleasant "
            "interaction' and 'happier communication'."
        ),
        anchors={
            1: "Flat, impatient or cold; children are scolded or ignored.",
            2: "Polite but monotone or businesslike; little enthusiasm.",
            3: "Friendly and encouraging most of the time.",
            4: "Consistently warm and lively; specific praise; children visibly enjoy the class.",
        },
        weight=0.20,
    ),
    Dimension(
        id="flow",
        name="Teaching flow & pacing",
        looks_for=(
            "Well-paced lesson with clear explanations and purposeful activities (puzzles, games, topic videos). "
            "Silence is fine when children are solving a puzzle or playing; long unexplained dead air, "
            "disorganisation or a lesson that runs out of material is not."
        ),
        anchors={
            1: "Disorganised; long unexplained gaps; little actual teaching.",
            2: "Some teaching but uneven pacing or long idle periods.",
            3: "Clear structure and explanations; activities have a purpose.",
            4: "Tight pacing, varied activities (puzzles, games, videos) tied to the topic, no wasted time.",
        },
        weight=0.15,
    ),
    Dimension(
        id="closing",
        name="Closing & homework",
        looks_for=(
            "A proper conclusion: recap of what was learned, homework assigned, next class mentioned, "
            "friendly goodbye. Assessors note 'should give HWs' and 'need a better conclusion'."
        ),
        anchors={
            1: "Class just stops; no recap, no homework.",
            2: "Goodbye only, or homework mentioned in passing with no recap.",
            3: "Homework or recap given, plus a clear goodbye / next-class mention.",
            4: "Clear recap of the lesson, specific homework, next class previewed, warm goodbye.",
        },
        weight=0.10,
    ),
    Dimension(
        id="setup",
        name="Professional setup (camera, background, audio/visual)",
        looks_for=(
            "Teacher's camera on with face clearly visible and well lit, branded 8x8 virtual background, "
            "clean screen sharing, no repeated audio/video problems."
        ),
        anchors={
            1: "Teacher camera off or face not visible for most of the class, or no branded background "
               "with repeated AV problems.",
            2: "Camera/face often missing, poor lighting, or background causing clarity problems.",
            3: "Camera on and 8x8 background used most of the time; minor issues.",
            4: "Face clearly visible and well lit throughout, 8x8 background, smooth screen sharing.",
        },
        weight=0.10,
    ),
]

DIMENSION_IDS = [d.id for d in DIMENSIONS]

# weighted score -> grade
GRADE_CUTOFFS = [(3.25, "Excellent"), (2.6, "Good"), (2.0, "Average")]


def weighted_score(scores: dict[str, int], weights: dict[str, float] | None = None) -> float:
    w = weights or {d.id: d.weight for d in DIMENSIONS}
    total = sum(w[k] for k in scores)
    return sum(scores[k] * w[k] for k in scores) / total


# Missing face or 8x8 background means Poor regardless of teaching (D14).
STANDARDS = {
    "teacher_face_visible_pct": (0.25, "the teacher's face was visible for only {v:.0%} of their speaking time"),
    "branded_background_pct": (0.25, "the 8x8 branded background was present for only {v:.0%} of the class"),
}


def standards_failures(visual: dict | None) -> list[str]:
    """Reasons the setup standard is not met (empty if it is, or if it cannot be measured)."""
    if not visual:
        return []
    return [msg.format(v=visual[k]) for k, (limit, msg) in STANDARDS.items()
            if visual.get(k) is not None and visual[k] < limit]


def grade_for(score: float, cutoffs: list[tuple[float, str]] | None = None) -> str:
    for threshold, grade in cutoffs or GRADE_CUTOFFS:
        if score >= threshold:
            return grade
    return "Poor"


def rubric_text() -> str:
    lines = []
    for d in DIMENSIONS:
        lines.append(f"### {d.id}: {d.name}\n{d.looks_for}")
        lines.extend(f"  {k} = {v}" for k, v in d.anchors.items())
        lines.append("")
    return "\n".join(lines)
