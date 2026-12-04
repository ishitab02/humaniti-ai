"""HTML report and JSON export."""

from __future__ import annotations

import html
import json
import re

from .judge import REFERENCE_METRICS, ROLE_DEPENDENT
from .pipeline import Result
from .rubric import DIMENSIONS, grade_for

GRADES = ["Poor", "Average", "Good", "Excellent"]
COLOURS = {"Excellent": "#2e7d4f", "Good": "#3d6ea5", "Average": "#b7791f", "Poor": "#b4382b"}

CSS = """
<style>
.cq{--ink:#1c2321;--muted:#5e6a64;--rule:#dce2d8;--sq-dark:#5b7f4a;--sq-light:#e4ead8;--paper:#fff;
 font-family:'Public Sans',system-ui,sans-serif;color:var(--ink);line-height:1.5;font-size:15px;
 background:var(--paper);border:1px solid var(--rule);border-radius:14px;padding:26px 28px;color-scheme:light}
/* explicit colours so Gradio's own theme cannot override the report */
.cq,.cq h1,.cq h2,.cq h3,.cq h4,.cq p,.cq li,.cq td,.cq th,.cq span,.cq div,.cq b,.cq strong,.cq em,.cq small,
.cq summary{color:var(--ink) !important}
.cq .disp{font-family:'Bricolage Grotesque','Public Sans',sans-serif}
.cq .mono{font-family:'JetBrains Mono',ui-monospace,monospace}
.cq .eyebrow{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted) !important;font-weight:600}
.cq .verdict{display:grid;grid-template-columns:auto 1fr;gap:6px 28px;align-items:end;padding-bottom:20px;
 border-bottom:1px solid var(--rule)}
.cq .grade{font-family:'Bricolage Grotesque',sans-serif;font-size:56px;font-weight:700;line-height:1;letter-spacing:-.02em}
.cq .ladder{display:flex;border:1px solid var(--rule);border-radius:6px;overflow:hidden;width:max-content}
.cq .ladder span{width:84px;padding:8px 0;text-align:center;font-size:12.5px;font-weight:600}
.cq .ladder span:nth-child(odd){background:var(--sq-light)}
.cq .ladder span:nth-child(even){background:#cfd9c0}
.cq .ladder span.on{color:#fff !important}
.cq .facts{grid-column:1 / -1;display:flex;flex-wrap:wrap;gap:6px 22px;margin-top:14px;font-size:14px}
.cq .facts b{font-family:'JetBrains Mono',monospace;font-weight:600}
.cq .meta{grid-column:1 / -1;font-size:13px;color:var(--muted) !important}
.cq .alert{margin-top:18px;border-radius:10px;padding:14px 16px;background:#fbeceb;border:1px solid #efc2bd}
.cq .alert b{color:#8f2a20 !important}
.cq h3{font-family:'Bricolage Grotesque',sans-serif !important;font-size:21px !important;font-weight:650 !important;margin:30px 0 12px !important;letter-spacing:-.01em}
.cq .cols{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:22px}
.cq .box{border-radius:10px;padding:14px 18px;background:#f6f8f3}
.cq .box.good{border-top:3px solid var(--sq-dark)}
.cq .box.fix{border-top:3px solid #b7791f}
.cq .box ul,.cq .dim ul,.cq .lim ul{margin:8px 0 0 18px;padding:0}
.cq li{margin:5px 0}
.cq .dim{border:1px solid var(--rule);border-radius:10px;padding:16px 18px;margin:12px 0}
.cq .dimhead{display:flex;justify-content:space-between;align-items:center;gap:12px}
.cq .dimname{font-weight:650;font-size:16px}
.cq .rank{display:flex;align-items:center;gap:8px;font-family:'JetBrains Mono',monospace;font-size:13px}
.cq .rank i{display:inline-block;width:18px;height:18px}
.cq .rank i:nth-child(odd){background:var(--sq-light)}
.cq .rank i:nth-child(even){background:#cfd9c0}
.cq .rank i.on{background:var(--sq-dark) !important}
.cq .why{margin:8px 0 4px;color:#3a4440 !important}
.cq .ev{font-size:14px;list-style:none;margin-left:-18px !important;display:flex;gap:10px}
.cq .ts{font-family:'JetBrains Mono',monospace;font-size:12.5px;color:var(--sq-dark) !important;font-weight:600;
 white-space:nowrap;min-width:64px}
.cq .tablewrap{overflow-x:auto}
.cq table{border-collapse:collapse;font-size:13.5px;width:100%}
.cq table,.cq tr,.cq th,.cq td{border:none !important}
.cq th,.cq td{padding:8px 10px !important;text-align:left;border-bottom:1px solid var(--rule) !important;background:transparent}
.cq td:first-child{min-width:230px}
.cq th{font-size:12px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted) !important;font-weight:600}
.cq td:nth-child(n+2){font-family:'JetBrains Mono',monospace;font-size:13px}
.cq td:nth-child(2){background:#f1f5ec;font-weight:700}
.cq .lim{background:#fdf6e7;border:1px solid #efdcae;border-radius:10px;padding:12px 16px;font-size:14px}
.cq .small{font-size:12.5px;color:var(--muted) !important;margin-top:10px}
@media(max-width:760px){.cq{padding:18px}.cq .cols{grid-template-columns:1fr}.cq .verdict{grid-template-columns:1fr}
 .cq .ladder span{width:68px}.cq .grade{font-size:44px}}
</style>
"""


def _plain(text: str) -> str:
    """Swap the model's dashes for plain punctuation."""
    text = re.sub(r"(\d)\s*[–—]\s*(\d)", r"\1 to \2", text)
    text = re.sub(r"\s*—\s*", ", ", text)
    return text.replace("–", "-")


def _e(x) -> str:
    return html.escape(_plain(str(x)))


PERCENT_KEYS = {"speech_coverage", "teacher_talk_share", "teacher_face_visible_pct", "branded_background_pct"}


def _fmt(v, key: str = "") -> str:
    if v is None:
        return "n/a"
    if key in PERCENT_KEYS:
        return f"{float(v):.0%}"
    if isinstance(v, float):
        return f"{v:.0f}" if v.is_integer() else f"{v:.2f}".rstrip("0").rstrip(".")
    return _e(v)


def render(r: Result, reference: dict | None) -> str:
    a = r.assessment
    j = a.judgement
    col = COLOURS.get(a.grade, "#555")
    names = {d.id: d.name for d in DIMENSIONS}
    out = [CSS, '<div class="cq">']

    ladder = "".join(f'<span class="on" style="background:{COLOURS[g]}">{g}</span>' if g == a.grade
                     else f"<span>{g}</span>" for g in GRADES)
    source = "Zoom transcript" if r.transcript.source == "vtt" else "automatic speech-to-text"
    out.append('<div class="verdict">'
               f'<div><div class="eyebrow">Overall grade</div>'
               f'<div class="grade" style="color:{col} !important">{_e(a.grade)}</div></div>'
               f'<div class="ladder" aria-label="Grade scale">{ladder}</div>'
               f'<div class="facts"><span>Rubric score <b>{a.rubric_score:.2f}</b> / 4</span>'
               f'<span>Confidence <b>{_e(a.confidence)}</b></span>'
               f'<span>Reviewer\'s overall impression <b>{_e(a.holistic_grade)}</b></span></div>'
               f'<div class="meta">{_e(j.session_type)} · {r.features.span_min} min analysed'
               + (f' of {r.duration_min} min' if r.duration_min else '')
               + f' · {source} · {_e(a.model)}</div></div>')
    if a.standards_failures:
        out.append('<div class="alert"><b>Graded Poor: 8x8\'s professional setup standard not met.</b> '
                   + "; ".join(_e(x) for x in a.standards_failures) + ". 8x8's assessors treat this as a quality "
                   f"issue regardless of the teaching. The teaching alone scored {a.rubric_score:.2f} / 4, "
                   f"which would be {_e(grade_for(a.rubric_score))}.</div>")

    out.append('<div class="cols">')
    out.append('<div class="box good"><div class="eyebrow">What went well</div><ul>'
               + "".join(f"<li>{_e(s)}</li>" for s in j.strengths) + "</ul></div>")
    out.append('<div class="box fix"><div class="eyebrow">What to improve</div><ul>'
               + "".join(f"<li>{_e(s)}</li>" for s in j.improvements) + "</ul></div>")
    out.append("</div>")

    out.append("<h3>Rubric</h3>")
    for d in j.dimensions:
        squares = "".join(f'<i class="{"on" if i <= d.score else ""}"></i>' for i in range(1, 5))
        ev = "".join(f'<li class="ev"><span class="ts">{_e(e.timestamp)}</span><span>{_e(e.observation)}</span></li>'
                     for e in d.evidence)
        out.append(f'<div class="dim"><div class="dimhead"><span class="dimname">{_e(names.get(d.id, d.id))}</span>'
                   f'<span class="rank" title="{d.score} of 4">{squares}<span>{d.score}/4</span></span></div>'
                   f'<div class="why">{_e(d.rationale)}</div><ul>{ev}</ul></div>')

    vals = r.features.to_dict() | (r.visual.to_dict() if r.visual else {})
    out.append("<h3>Measured signals</h3>")
    out.append('<div class="tablewrap"><table><tr><th>Signal</th><th>This class</th>'
               + "".join(f"<th>Typical {g}</th>" for g in reversed(GRADES)) + "</tr>")
    roles_known = r.transcript.source == "vtt"
    for key, desc in REFERENCE_METRICS:
        if key not in vals or (not roles_known and key in ROLE_DEPENDENT):
            continue
        refs = "".join(f"<td>{_fmt((reference or {}).get(g, {}).get(key), key)}</td>" for g in reversed(GRADES))
        out.append(f"<tr><td>{_e(desc)}</td><td>{_fmt(vals.get(key), key)}</td>{refs}</tr>")
    out.append("</table></div>")
    out.append('<div class="small">Typical values are medians of 8x8\'s labelled sample (2 classes per grade): '
               "a guide, not a threshold. Silence can be purposeful (puzzle solving, practice games), so the "
               "reviewer judges it in context."
               + ("" if roles_known else " Talk-share and turn-taking signals are hidden: without a Zoom transcript "
                  "the speakers cannot be identified reliably.") + "</div>")

    lims = list(a.limitations) + list(j.caveats)
    if lims:
        out.append('<h3>Limitations</h3><div class="lim"><ul>'
                   + "".join(f"<li>{_e(x)}</li>" for x in lims) + "</ul></div>")
    out.append('<p class="small">How it works: the transcript is measured for interaction, timing and lesson '
               "structure. Video frames are checked on this server for camera, face and the 8x8 background, and "
               "never leave it. A language model then scores six dimensions taken from 8x8's assessor feedback, "
               "citing timestamps. Names are replaced before any text reaches the model, and the recording is "
               "deleted after processing.</p>")
    out.append("</div>")
    return "".join(out)


def to_json(r: Result) -> str:
    a = r.assessment
    return json.dumps({
        "grade": a.grade, "confidence": a.confidence, "rubric_score": a.rubric_score,
        "holistic_grade": a.holistic_grade, "model": a.model, "limitations": a.limitations,
        "standards_failures": a.standards_failures,
        "judgement": a.judgement.model_dump(),
        "signals": {k: v for k, v in r.features.to_dict().items()
                    if not isinstance(v, (list, dict))} | (r.visual.to_dict() if r.visual else {}),
    }, indent=2, ensure_ascii=False).replace("\u2014", ",").replace("\u2013", "-")
