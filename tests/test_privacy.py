from pathlib import Path

from class_quality.privacy import build_redactor, count_name_addresses
from class_quality.transcript import load_vtt

VTT = """WEBVTT

00:00:01.000 --> 00:00:03.000
Priya Teacher: Hello, Rohit! Hi Rohan, can you turn on your camera?

00:00:04.000 --> 00:00:05.000
Rohith S: Yes ma'am, I am here.

00:00:06.000 --> 00:00:07.000
mom's iPhone: Hi, I joined.

00:00:08.000 --> 00:00:12.000
Priya Teacher: Okay Rohan, the knight moves in an L. Good job, Rohith. Priya will share the screen.
"""


def test_redacts_display_names_variants_and_vocatives():
    t = load_vtt(VTT)
    aliases, redact = build_redactor(t)
    assert aliases == {"Priya Teacher": "Teacher", "Rohith S": "Child 1", "mom's iPhone": "Child 2"}
    out = " ".join(redact(s.text) for s in t.segments)
    for name in ("Rohit", "Rohith", "Rohan", "Priya"):
        assert name not in out
    # chess vocabulary and ordinary words survive
    assert "knight" in out and "camera" in out


def test_spoken_only_names_become_placeholder_and_are_counted():
    vtt = """WEBVTT

00:00:01.000 --> 00:00:03.000
T Teacher: Hello, Kiran! Hi, Riya! Your name is Kabir, right?

00:00:04.000 --> 00:00:05.000
Kid One: Yes.

00:00:06.000 --> 00:00:08.000
T Teacher: Good job. Now the knight moves.
"""
    t = load_vtt(vtt)
    _, redact = build_redactor(t)
    assert redact(t.segments[0].text) == "Hello, [name]! Hi, [name]! Your name is [name], right?"
    assert count_name_addresses(t, redact) == 1


def test_trailing_vocative_is_redacted_but_ordinary_words_are_not():
    vtt = """WEBVTT

00:00:01.000 --> 00:00:03.000
T Teacher: Welcome to today's session, Tanvi. Move the rook, okay.

00:00:04.000 --> 00:00:05.000
Kid One: Yes ma'am, Bishop.

00:00:06.000 --> 00:00:08.000
T Teacher: the bishop is good, very nice.
"""
    t = load_vtt(vtt)
    _, redact = build_redactor(t)
    assert redact(t.segments[0].text) == "Welcome to today's session, [name]. Move the rook, okay."
    assert redact(t.segments[1].text) == "Yes ma'am, Bishop."   # 'bishop' appears lower-case elsewhere


def test_unlisted_names_mid_sentence_are_redacted():
    vtt = """WEBVTT

1
00:00:01.000 --> 00:00:04.000
Teacher Tina: Okay, that is Zubeida just attacking the king.

2
00:00:05.000 --> 00:00:08.000
Teacher Tina: Did everyone finish the book? Everybody? Okhrena?
"""
    t = load_vtt(vtt)
    _, redact = build_redactor(t)
    out = " ".join(redact(s.text) for s in t.segments)
    if Path("/usr/share/dict/words").exists():
        assert "Zubeida" not in out and "Okhrena" not in out
    assert "king" in out and "book" in out
