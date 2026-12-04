from pathlib import Path

from class_quality import features as F
from class_quality.judge import Assessment, DimensionJudgement, Evidence, Judgement
from class_quality.pipeline import Result
from class_quality.report import render, to_json
from class_quality.rubric import DIMENSION_IDS
from class_quality.transcript import load_vtt

T = load_vtt((Path(__file__).parent / "fixtures" / "mini_class.vtt").read_text())


def _result() -> Result:
    j = Judgement(
        session_type="group class",
        dimensions=[DimensionJudgement(id=d, score=3, evidence=[Evidence(timestamp="00:05", observation="greets <all>")],
                                       rationale="ok") for d in DIMENSION_IDS],
        strengths=["Warm greeting"], improvements=["Set homework"], holistic_grade="Good", confidence="medium",
    )
    a = Assessment(grade="Good", rubric_score=3.0, holistic_grade="Good", confidence="medium", judgement=j,
                   model="test:model", signals_text="", limitations=["No video supplied"])
    return Result(a, F.compute(T), None, T, None)


def test_render_contains_grade_evidence_and_escapes_html():
    html = render(_result(), {"Excellent": {"speech_coverage": 0.77, "dead_air_count": 0.0}})
    assert "Good" in html and "00:05" in html
    assert "greets &lt;all&gt;" in html          # model output is escaped
    assert "77%" in html                           # percentage metric formatted as percent
    assert "<td>0</td>" in html                    # count metric NOT formatted as a percentage
    assert "No video supplied" in html


def test_json_export_has_no_raw_names():
    out = to_json(_result())
    assert "Arjun" not in out and "Teacher Tina" not in out


def test_role_metrics_withheld_without_speaker_names():
    """ASR transcripts have guessed speaker roles; talk share / turn-taking must not reach the judge."""
    from class_quality.judge import render_signals

    t = load_vtt((Path(__file__).parent / "fixtures" / "mini_class.vtt").read_text())
    f = F.compute(t)
    known = render_signals(f, lambda s: s, None, roles_known=True)
    unknown = render_signals(f, lambda s: s, None, roles_known=False)
    assert "share of all words spoken" in known
    assert "SPEAKER ROLES ARE UNKNOWN" in unknown
    assert "share of all words spoken" not in unknown


def test_standards_rule_caps_grade_and_explains():
    from class_quality.rubric import standards_failures

    assert standards_failures({"teacher_face_visible_pct": 0.03, "branded_background_pct": 0.83}) == [
        "the teacher's face was visible for only 3% of their speaking time"]
    assert standards_failures({"teacher_face_visible_pct": 0.39, "branded_background_pct": 0.0})[0].startswith(
        "the 8x8 branded background")
    assert standards_failures({"teacher_face_visible_pct": 0.39, "branded_background_pct": 0.71}) == []
    assert standards_failures(None) == []  # no video
    assert standards_failures({"teacher_face_visible_pct": None}) == []
