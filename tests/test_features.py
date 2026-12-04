from pathlib import Path

from class_quality.features import compute
from class_quality.transcript import load_vtt

T = load_vtt((Path(__file__).parent / "fixtures" / "mini_class.vtt").read_text())
F = compute(T)


def test_dead_air_detects_the_50s_gap_with_context():
    # media ends at 30s, next speech at 80s -> one 50s gap
    assert F.dead_air_count == 1
    assert F.longest_gap_s == 50
    assert F.dead_air_examples[0]["at"] == "00:30"
    assert F.dead_air_examples[0]["said_before"].startswith("[media]")


def test_media_not_counted_as_teacher_talk():
    # teacher words: 4 + 10 + 9 + 13 = 36 ; student words: 2 + 4 + 6 = 12
    assert F.teacher_talk_share == round(36 / 48, 2)
    assert F.media_min == round(9.5 / 60, 1)


def test_interaction_counts():
    # teacher->student switches: cue1->2, cue3->4, cue7->8
    assert F.teacher_to_student_switches_per_min == round(3 / (81 / 60), 2)
    assert F.n_students_spoke == 1  # Arjun has 8 words; Meera only 4 (< 5) so she does not count
    assert F.students_named_by_teacher == ["Arjun K"]


def test_structure_hits():
    assert F.opening_greeting and F.opening_rapport
    assert F.minutes_to_first_recap == 0.2  # "last class" at 17s, teacher starts at 5s
    assert F.homework[0].t == "01:20"
    assert F.closing_next_class and F.closing_farewell
