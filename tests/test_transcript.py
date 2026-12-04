from pathlib import Path

from class_quality.transcript import fmt_ts, load_vtt, parse_vtt

FIXTURE = (Path(__file__).parent / "fixtures" / "mini_class.vtt").read_text()


def test_parse_counts_and_timestamps():
    segs = parse_vtt(FIXTURE)
    assert len(segs) == 8
    assert segs[0].start == 5.0 and segs[0].end == 7.0
    assert segs[0].speaker == "Teacher Tina"


def test_multiline_cue_is_joined():
    media = parse_vtt(FIXTURE)[5]
    assert media.text.endswith("two pieces at once.")


def test_roles_case_insensitive_teacher_and_media():
    t = load_vtt(FIXTURE)
    assert t.teacher == "Teacher Tina"
    roles = [s.role for s in t.segments]
    assert roles.count("teacher") == 4  # includes the lower-cased "teacher tina" cue
    assert roles.count("media") == 1
    assert set(t.students()) == {"Arjun K", "Meera's iPad"}
    assert t.notes  # media note present


def test_missing_cue_ids_and_crlf():
    text = "WEBVTT\r\n\r\n00:00:01.000 --> 00:00:02.000\r\nA: hi\r\n00:00:03.000 --> 00:00:04.000\r\nB: yo\r\n"
    segs = parse_vtt(text)
    assert [s.speaker for s in segs] == ["A", "B"]


def test_rejects_non_vtt():
    import pytest

    with pytest.raises(ValueError):
        load_vtt("just some text")


def test_fmt_ts():
    assert fmt_ts(65) == "01:05"
    assert fmt_ts(3725) == "1:02:05"


def test_display_names_with_dots_and_symbols():
    text = (
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nfirst.last: hello there\n\n"
        "00:00:03.000 --> 00:00:04.000\n@kid_name@school: hi! ok\n"
    )
    segs = parse_vtt(text)
    assert [s.speaker for s in segs] == ["first.last", "@kid_name@school"]
    assert segs[0].text == "hello there"
