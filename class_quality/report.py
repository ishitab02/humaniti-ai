"""HTML report and JSON export."""

from __future__ import annotations

import html
import json

from .judge import REFERENCE_METRICS, ROLE_DEPENDENT
from .pipeline import Result
from .rubric import DIMENSIONS, grade_for

COLOURS = {"Excellent": "#1b7f4c", "Good": "#3a7bd5", "Average": "#c98a12", "Poor": "#c0392b"}
CSS = """
<style>
.cq{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#1d2430;max-width:980px;line-height:1.45}
.cq h3{margin:22px 0 8px;font-size:17px}
.cq .head{display:flex;gap:18px;align-items:center;flex-wrap:wrap;margin-bottom:6px}
.cq .badge{color:#fff;font-weight:700;font-size:26px;padding:10px 22px;border-radius:12px}
.cq .meta{color:#4a5566;font-size:14px}
.cq .meta b{color:#1d2430}
.cq .cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.cq .box{border:1px solid #e3e7ee;border-radius:10px;padding:12px 14px;background:#fff}
.cq ul{margin:6px 0 0 18px;padding:0}
.cq li{margin:3px 0}
.cq .dim{border:1px solid #e3e7ee;border-radius:10px;padding:12px 14px;margin:10px 0;background:#fff}
.cq .dimhead{display:flex;justify-content:space-between;align-items:center;font-weight:600}
.cq .dots span{display:inline-block;width:12px;height:12px;border-radius:50%;margin-left:4px;background:#e3e7ee}
.cq .dots span.on{background:#3a7bd5}
.cq .ev{font-size:14px;color:#333}
.cq .ts{font-family:ui-monospace,Menlo,monospace;background:#eef2f8;border-radius:4px;padding:0 5px;margin-right:6px}
.cq table{border-collapse:collapse;font-size:13.5px;width:100%}
.cq th,.cq td{border-bottom:1px solid #eef0f4;padding:5px 8px;text-align:left}
.cq th{color:#4a5566;font-weight:600}
.cq .lim{background:#fff8e6;border:1px solid #f1dfaa;border-radius:10px;padding:10px 14px;font-size:14px}
.cq .small{font-size:12.5px;color:#6b7586}
@media(max-width:720px){.cq .cols{grid-template-columns:1fr}}
</style>
"""


def _e(x) -> str:
    return html.escape(str(x))


PERCENT_KEYS = {"speech_coverage", "teacher_talk_share", "teacher_face_visible_pct", "branded_background_pct"}


def _fmt(v, key: str = "") -> str:
    if v is None:
        return "—"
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
    out.append('<div class="head">'
               f'<div class="badge" style="background:{col}">{_e(a.grade)}</div>'
               f'<div class="meta">Confidence: <b>{_e(a.confidence)}</b> · rubric score <b>{a.rubric_score:.2f}</b>/4'
               f' · reviewer\'s overall impression: <b>{_e(a.holistic_grade)}</b><br>'
               f'{_e(j.session_type)} · {r.features.span_min} min analysed'
               + (f' · {r.duration_min} min recording' if r.duration_min else '')
               + f' · transcript: {"Zoom" if r.transcript.source == "vtt" else "automatic speech-to-text"}'
               f' · model: {_e(a.model)}</div></div>')
    if a.standards_failures:
        out.append('<div class="box" style="border-left:4px solid #b42318;margin-top:8px"><b>Graded Poor: '
                   "8x8's professional setup standard not met.</b> "
                   + "; ".join(_e(x) for x in a.standards_failures) + ". 8x8's assessors treat this as a quality "
                   f"issue regardless of the teaching; the teaching alone scored {a.rubric_score:.2f}/4 "
                   f"(would be {_e(grade_for(a.rubric_score))}).</div>")

    out.append('<div class="cols">')
    out.append('<div class="box"><b>What went well</b><ul>' + "".join(f"<li>{_e(s)}</li>" for s in j.strengths)
               + "</ul></div>")
    out.append('<div class="box"><b>What to improve</b><ul>' + "".join(f"<li>{_e(s)}</li>" for s in j.improvements)
               + "</ul></div>")
    out.append("</div>")

    out.append("<h3>Rubric (from 8x8's own assessor criteria)</h3>")
    for d in j.dimensions:
        dots = "".join(f'<span class="{"on" if i <= d.score else ""}"></span>' for i in range(1, 5))
        ev = "".join(f'<li class="ev"><span class="ts">{_e(e.timestamp)}</span>{_e(e.observation)}</li>'
                     for e in d.evidence)
        out.append(f'<div class="dim"><div class="dimhead"><span>{_e(names.get(d.id, d.id))}</span>'
                   f'<span class="dots" title="{d.score}/4">{d.score}/4 {dots}</span></div>'
                   f'<div style="margin:6px 0">{_e(d.rationale)}</div><ul>{ev}</ul></div>')

    # measured signals vs reference
    vals = r.features.to_dict() | (r.visual.to_dict() if r.visual else {})
    out.append("<h3>Measured signals vs. 8x8's labelled classes</h3>")
    out.append('<table><tr><th>Signal</th><th>This class</th>'
               + "".join(f"<th>Typical {g}</th>" for g in ["Excellent", "Good", "Average", "Poor"]) + "</tr>")
    roles_known = r.transcript.source == "vtt"
    for key, desc in REFERENCE_METRICS:
        if key not in vals or (not roles_known and key in ROLE_DEPENDENT):
            continue
        refs = "".join(f"<td>{_fmt((reference or {}).get(g, {}).get(key), key)}</td>"
                       for g in ["Excellent", "Good", "Average", "Poor"])
        out.append(f"<tr><td>{_e(desc)}</td><td><b>{_fmt(vals.get(key), key)}</b></td>{refs}</tr>")
    out.append("</table>")
    out.append('<div class="small">Typical values are medians of the labelled sample (2 classes per grade), so '
               "treat them as orientation, not thresholds. Silence can be purposeful (puzzle solving, practice games); "
               "the reviewer judges it in context."
               + ("" if roles_known else " Talk-share and turn-taking signals are hidden: without a Zoom transcript "
                  "the speakers are not identified reliably.") + "</div>")

    lims = list(a.limitations) + list(j.caveats)
    if lims:
        out.append('<h3>Limitations of this assessment</h3><div class="lim"><ul>'
                   + "".join(f"<li>{_e(x)}</li>" for x in lims) + "</ul></div>")
    out.append('<p class="small">How it works: the Zoom transcript (or local speech-to-text) is measured for '
               "interaction, timing and lesson structure; video frames are checked locally for camera, face and "
               "the 8x8 background (frames never leave the server); a language model then scores six rubric "
               "dimensions derived from 8x8's assessor feedback, citing timestamps. Children and teachers are "
               "pseudonymised before any text is sent to the model. The recording is deleted after processing.</p>")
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
    }, indent=2)
