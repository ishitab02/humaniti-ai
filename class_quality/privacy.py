"""Replace names with Teacher / Child N / [name] before text is sent to the LLM.

Names mentioned outside the patterns below can slip through (see README).
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import cache
from pathlib import Path

from .transcript import Transcript

_DEVICE_WORDS = {"iphone", "ipad", "android", "galaxy", "user", "admin", "guest", "hp", "laptop", "desktop",
                 "phone", "audio", "shared", "by", "the", "and", "mom", "dad", "mother", "father"}


def speaker_aliases(t: Transcript) -> dict[str, str]:
    alias: dict[str, str] = {}
    n = 0
    for s in t.segments:
        if s.speaker in alias:
            continue
        if s.role == "teacher":
            alias[s.speaker] = "Teacher"
        elif s.role == "media":
            alias[s.speaker] = "Media"
        elif s.role == "student":
            n += 1
            alias[s.speaker] = f"Child {n}"
        else:
            alias[s.speaker] = "Unknown"
    return alias


def _name_tokens(name: str) -> set[str]:
    toks = re.findall(r"[A-Za-z][A-Za-z'’]+", name)
    out = set()
    for tok in toks:
        base = re.sub(r"['’]s$", "", tok)
        if len(base) >= 3 and base.casefold() not in _DEVICE_WORDS:
            out.add(base)
    return out


# capitalised words that aren't names
_NOT_NAMES = {
    "okay", "ok", "yes", "yeah", "no", "so", "now", "then", "good", "very", "hello", "hi", "hey", "bye",
    "everyone", "everybody", "guys", "all", "ma'am", "mam", "sir", "miss", "teacher", "child", "media",
    "king", "queen", "rook", "bishop", "knight", "pawn", "check", "checkmate", "white", "black", "today",
    "next", "here", "there", "what", "why", "how", "who", "where", "when", "please", "sorry", "thank",
    "thanks", "great", "nice", "correct", "right", "wait", "come", "look", "see", "let", "can", "could",
    "this", "that", "these", "those", "anyone", "somebody", "excellent", "super", "perfect", "well", "done",
    "just", "one", "two", "three", "first", "last", "again", "also", "and", "but", "because", "maybe",
    "sure", "fine", "alright", "really", "wow", "oh", "um", "uh", "hmm", "zoom", "lichess", "chess",
    "mom", "mother", "father", "dad", "god", "friend", "friends", "class", "puzzle", "game", "you", "your",
}
_VOCATIVE = re.compile(
    r"(?:\b(?i:hello|hi|hey|bye|thank you|thanks|good job|very good|well done|good evening|good morning|"
    r"okay|ok|yes|come on)[,!.]?\s+|^)([A-Z][a-z]{2,})(?=[,?!.]|\s*$)"
)
_INTRODUCTION = re.compile(r"(?i:my name is|your name is|name is|i am|i'm|this is)\s+([A-Z][a-z]{2,})\b")
# "Very nice, X!"
_TRAILING = re.compile(r",\s+([A-Z][a-z]{2,})(?=[.?!]|\s*$)")


# any capitalised word except the first of a line, e.g. "that is X just", "Everybody? X?"
_MID_SENTENCE = re.compile(r"(?<=\S )([A-Z][a-z]{2,})\b")


@cache
def _english() -> frozenset[str]:
    p = Path("/usr/share/dict/words")
    return frozenset(w.strip().casefold() for w in p.open()) if p.exists() else frozenset()


def _similar(a: str, b: str, threshold: float = 0.75) -> bool:
    return SequenceMatcher(None, a.casefold(), b.casefold()).ratio() >= threshold


NAME_PLACEHOLDER = "[name]"
_ADDRESS = re.compile(r"\[name\]|\bChild \d+\b")


def count_name_addresses(t: Transcript, redact) -> int:
    """Teacher lines that address a child by name."""
    return sum(1 for s in t.segments if s.role == "teacher" and _ADDRESS.search(redact(s.text)))


def build_redactor(t: Transcript):
    """Return (speaker aliases, redact).

    Matches display-name tokens, their spelling variants, and names in "hello X" / "my name is X"
    positions. Spoken names become "[name]": Zoom misspells them too inconsistently to give each
    child a stable alias.
    """
    aliases = speaker_aliases(t)
    token_alias: dict[str, str] = {}
    for name, alias in aliases.items():
        if alias == "Unknown":
            continue
        target = "Teacher" if alias == "Media" else alias  # "Audio shared by <teacher>"
        for tok in _name_tokens(name):
            token_alias.setdefault(tok.casefold(), target)

    all_text = " ".join(s.text for s in t.segments)
    lower_words = set(re.findall(r"\b[a-z][a-z']+\b", all_text))
    words = set(re.findall(r"\b[A-Z][a-z']{2,}\b", all_text))
    for w in words:
        key = w.casefold()
        if key in token_alias or key in _NOT_NAMES:
            continue
        match = next((a for tok, a in token_alias.items() if _similar(key, tok)), None)
        if match:
            token_alias[key] = match
    for seg in t.segments:
        for w in _VOCATIVE.findall(seg.text) + _INTRODUCTION.findall(seg.text) + _TRAILING.findall(seg.text):
            key = w.casefold()
            if key not in token_alias and key not in _NOT_NAMES and key not in lower_words:
                token_alias[key] = NAME_PLACEHOLDER

    # safety net: a capitalised mid-sentence word that isn't English and never appears in lowercase
    english = _english()
    if english:
        for seg in t.segments:
            for w in _MID_SENTENCE.findall(seg.text):
                key = w.casefold()
                if key not in token_alias and key not in _NOT_NAMES and key not in lower_words and key not in english:
                    token_alias[key] = NAME_PLACEHOLDER

    # longest first
    replacements = [(re.compile(rf"\b{re.escape(tok)}\b", re.I), a)
                    for tok, a in sorted(token_alias.items(), key=lambda kv: -len(kv[0]))]

    def redact(text: str) -> str:
        for pat, rep in replacements:
            text = pat.sub(rep, text)
        return text

    return aliases, redact
