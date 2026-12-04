"""Export Claude Code logs to Markdown with names, emails, keys and images removed.

uv run python scripts/export_ai_history.py ~/.claude/projects/<project>/*.jsonl -o ai-history/session.md
Skim the output before sharing it.
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from class_quality.dataset import iter_samples
from class_quality.privacy import _INTRODUCTION, _NOT_NAMES, _TRAILING, _VOCATIVE, _name_tokens
from class_quality.transcript import load_vtt

MAX_TOOL_OUTPUT = 1500
MAX_TOOL_INPUT = 1200
# extra private names, one per line (gitignored)
EXTRA_NAMES_FILE = Path(__file__).resolve().parents[1] / "data" / "redact_extra.txt"
EXTRA_NAMES = ({ln.strip() for ln in EXTRA_NAMES_FILE.read_text().splitlines() if ln.strip()}
               if EXTRA_NAMES_FILE.exists() else set())
KEEP = {"Teacher", "Child", "Media", "Excellent", "Good", "Average", "Poor", "Claude", "Humaniti", "Zoom",
        "Gradio", "Ollama", "Groq", "OpenAI", "Python", "Eight", "Times", "Never", "Give", "Google", "Drive"}


def _dictionary() -> set[str]:
    p = Path("/usr/share/dict/words")
    return {w.strip().casefold() for w in p.open()} if p.exists() else set()


def dataset_names() -> set[str]:
    names = set(EXTRA_NAMES)
    english = _dictionary()
    for s in iter_samples(include_demo=True):
        if not s.vtt:
            continue
        t = load_vtt(s.vtt.read_text(encoding="utf-8", errors="ignore"))
        for spk in {x.speaker for x in t.segments}:
            names |= _name_tokens(spk)
        text = " ".join(x.text for x in t.segments)
        lower = set(re.findall(r"\b[a-z][a-z']+\b", text))
        for seg in t.segments:
            for w in _VOCATIVE.findall(seg.text) + _INTRODUCTION.findall(seg.text) + _TRAILING.findall(seg.text):
                if w.casefold() not in _NOT_NAMES and w.casefold() not in lower and w.casefold() not in english:
                    names.add(w)
    # words from the project's own code and docs aren't names
    root = Path(__file__).resolve().parents[1]
    vocab = set()
    for f in [*root.glob("docs/*.md"), root / "README.md", *root.glob("class_quality/*.py"), *root.glob("scripts/*.py")]:
        if f.exists() and f.name != "export_ai_history.py":
            vocab |= {w.casefold() for w in re.findall(r"[A-Za-z]{3,}", f.read_text(errors="ignore"))}
    return {n for n in names if n not in KEEP and n.casefold() not in _NOT_NAMES and len(n) >= 3
            and (n in EXTRA_NAMES or n.casefold() not in vocab)}


class Redactor:
    def __init__(self, names: set[str]):
        self.names = {n.casefold() for n in names}
        user = getpass.getuser()
        self.fixed = [
            (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
            (re.compile(r"\+?\d[\d ()-]{8,}\d"), "[phone]"),
            (re.compile(r"https?://\S*linkedin\.com\S*"), "[link]"),
            (re.compile(r"forms\.gle/\S+|drive\.google\.com/drive/folders/\S+"), "[link]"),
            (re.compile(rf"/Users/{re.escape(user)}\b"), "/Users/[user]"),
        ]
        # handles and ids from the private file
        self.fixed += [(re.compile(re.escape(t), re.I), "[redacted]") for t in EXTRA_NAMES if not t.isalpha()]
        # longer private names also inside other text, e.g. paths and regex patterns
        self.fixed += [(re.compile(re.escape(t), re.I), "[redacted]") for t in EXTRA_NAMES if t.isalpha() and len(t) >= 5]
        self.fixed += [
            (re.compile(r"\borg_[A-Za-z0-9]{16,}"), "[org-id]"),
            (re.compile(r"\b(sk-(proj-)?|gsk_|hf_)[A-Za-z0-9_-]{16,}"), "[api-key]"),
        ]
        self.word = re.compile(r"\b[A-Za-z][A-Za-z'’]{2,}\b")

    def _is_name(self, w: str) -> bool:
        k = re.sub(r"['’]s$", "", w).casefold()
        if k in self.names:
            return True
        if not w[:1].isupper() or len(k) < 5 or k in _NOT_NAMES or w in KEEP:
            return False
        return any(abs(len(k) - len(n)) <= 2 and SequenceMatcher(None, k, n).ratio() >= 0.85 for n in self.names)

    def __call__(self, text: str) -> str:
        for pat, rep in self.fixed:
            text = pat.sub(rep, text)
        return self.word.sub(lambda m: "[name]" if self._is_name(m.group(0)) else m.group(0), text)


def _text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for b in content or []:
        if b.get("type") == "text":
            parts.append(b.get("text", ""))
        elif b.get("type") == "image":
            parts.append("[image omitted: may show children]")
    return "\n".join(parts)


SHORTEN = {
    "This session is being continued from a previous conversation": "[automatic summary of the earlier conversation, omitted]",
    "Base directory for this skill": "[design guidance loaded from a skill, omitted]",
    "[Image": "[screenshot attached]",
}


def _drop_lines(text: str, pattern: re.Pattern | None) -> str:
    if pattern is None:
        return text
    return "\n".join(ln for ln in text.splitlines() if not pattern.search(ln))


def convert(paths: list[Path], redact: Redactor, skip: set[int] = frozenset(), brief: bool = False,
            drop: re.Pattern | None = None) -> str:
    out = ["# AI interaction history (Claude Code)", "",
           "Exported from Claude Code session logs with `scripts/export_ai_history.py`. Hidden reasoning, internal "
           "records and images are removed; names of children, tutors and organisers, e-mails and phone numbers "
           "are redacted. Tool outputs are truncated. Small talk, side questions, repository housekeeping and "
           "submission logistics are left out.", ""]
    n = 0
    skipping = False
    plans: list[int] = []

    def user_text(text: str) -> str | None:
        nonlocal n, skipping
        n += 1
        skipping = n in skip
        if skipping:
            return None
        for prefix, short in SHORTEN.items():
            if text.startswith(prefix):
                return f"**User:** {short}\n"
        text = _drop_lines(text, drop)
        return f"**User:**\n\n{redact(text)}\n" if text.strip() else None

    for p in paths:
        out.append(f"## Session `{p.stem[:8]}`\n")
        for line in p.open():
            d = json.loads(line)
            typ, msg = d.get("type"), d.get("message") or {}
            content = msg.get("content")
            if typ == "user":
                if isinstance(content, str):
                    if content.strip() and not content.strip().startswith("<"):
                        shown = user_text(content.strip())
                        if shown:
                            out.append(shown)
                    continue
                for b in content or []:
                    if b.get("type") == "text" and b.get("text", "").strip() and not b["text"].strip().startswith("<"):
                        shown = user_text(b["text"].strip())
                        if shown:
                            out.append(shown)
                    elif skipping:
                        continue
                    elif b.get("type") == "tool_result" and not brief:
                        body = _text(b.get("content"))
                        if len(body) > MAX_TOOL_OUTPUT:
                            body = body[:MAX_TOOL_OUTPUT] + f"\n… [{len(body) - MAX_TOOL_OUTPUT} more characters truncated]"
                        out.append("<details><summary>tool output</summary>\n\n```\n"
                                   + redact(body).replace("```", "'''") + "\n```\n</details>\n")
            elif typ == "assistant" and not skipping:
                for b in content or []:
                    if b.get("type") == "text" and b.get("text", "").strip():
                        text = _drop_lines(b["text"].strip(), drop)
                        if text.strip():
                            out.append(f"**Claude:**\n\n{redact(text)}\n")
                    elif b.get("type") == "tool_use" and brief:
                        inp = b.get("input", {})
                        if b.get("name") == "ExitPlanMode" and inp.get("plan"):
                            plans.append(len(out))
                            out.append("**Plan agreed:**\n\n" + redact(_drop_lines(inp["plan"], drop)) + "\n")
                            continue
                        desc = inp.get("description") or inp.get("file_path") or inp.get("query") or ""
                        desc = redact(_drop_lines(str(desc), drop)).strip()
                        if desc:
                            out.append(f"- _{b.get('name')}: {desc}_")
                    elif b.get("type") == "tool_use":
                        inp = b.get("input", {})
                        desc = inp.get("description") or inp.get("file_path") or ""
                        body = json.dumps(inp, ensure_ascii=False, indent=1)
                        if len(body) > MAX_TOOL_INPUT:
                            body = body[:MAX_TOOL_INPUT] + "\n… [truncated]"
                        out.append(f"<details><summary>tool call: {b.get('name')} — {redact(str(desc))}</summary>\n\n"
                                   "```json\n" + redact(body).replace("```", "'''") + "\n```\n</details>\n")
    for i in plans[:-1]:
        out[i] = "**Plan (earlier draft, superseded by the final plan below), omitted.**\n"
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("ai-history/claude_code_session.md"))
    ap.add_argument("--skip", default="", help="user messages to leave out, with what followed: 3,7,10-12,40-")
    ap.add_argument("--brief", action="store_true", help="tool calls as one line each, no tool output")
    ap.add_argument("--drop", default="", help="regex: lines matching it are left out")
    args = ap.parse_args()
    skip: set[int] = set()
    for part in filter(None, args.skip.split(",")):
        a, _, b = part.partition("-")
        skip |= set(range(int(a), (int(b) if b else 10_000) + 1)) if "-" in part else {int(a)}
    names = dataset_names()
    md = convert(args.logs, Redactor(names), skip, args.brief, re.compile(args.drop, re.I) if args.drop else None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md)
    print(f"wrote {args.out} ({len(md) / 1024:.0f} KB); redaction list: {len(names)} names")


if __name__ == "__main__":
    main()
