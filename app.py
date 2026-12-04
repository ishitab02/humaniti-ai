"""Gradio app. Run with: uv run python app.py"""

from __future__ import annotations

import logging
import os
import tempfile
import time
import traceback
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from class_quality import ingest, pipeline, report
from class_quality.llm import LLM
from class_quality.reference import load as load_reference

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

VIDEO_TYPES = [".mp4", ".mov", ".mkv", ".webm", ".m4v", ".m4a", ".mp3", ".wav"]
INTRO = """
## 8x8 class quality assessor
Upload a recorded class (or paste a link) and, if you have it, the **Zoom transcript (.vtt)** that comes with the
recording. You get a grade — **Poor / Average / Good / Excellent** — with timestamped evidence, scored against
the criteria 8x8's own assessors use (rapport, individual engagement, energy, flow, closing & homework, setup).

<small>Processing takes about 1–3 minutes with a transcript (longer without). Recordings are processed and then
deleted; video frames never leave this server; names are pseudonymised before any text reaches the language model.</small>
"""


def _path(f) -> Path | None:
    if f is None:
        return None
    return Path(f if isinstance(f, str) else f.name)


REPORTS_DIR = Path(tempfile.gettempdir()) / "class_quality_reports"
REPORT_TTL_S = 3600


def _purge_old_reports() -> None:
    """Delete reports older than an hour."""
    cutoff = time.time() - REPORT_TTL_S
    for p in REPORTS_DIR.glob("*.json"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
        except OSError:
            pass


def assess(video_file, video_url: str, vtt_file, progress=gr.Progress()):  # noqa: B008
    uploaded = [p for p in (_path(video_file), _path(vtt_file)) if p]
    _purge_old_reports()
    try:
        with ingest.workdir() as tmp:
            tmp = Path(tmp)
            video = _path(video_file)
            if video is None and video_url and video_url.strip():
                progress(0.01, desc="Downloading the recording")
                video = ingest.download(video_url.strip(), tmp)
            vtt_text = _path(vtt_file).read_text(encoding="utf-8", errors="ignore") if vtt_file else None
            if video is None and not vtt_text:
                raise gr.Error("Please upload a recording, paste a link, or upload a Zoom transcript.")

            reference = load_reference()
            result = pipeline.run(video, vtt_text, LLM(), tmp, reference=reference,
                                  progress=lambda f, m: progress(f, desc=m))
            html = report.render(result, reference)
            REPORTS_DIR.mkdir(exist_ok=True)
            json_path = REPORTS_DIR / f"{tmp.name}_assessment.json"
            json_path.write_text(report.to_json(result))
            return html, str(json_path)
    except gr.Error:
        raise
    except (ValueError, RuntimeError) as e:
        log.warning("Assessment failed: %s", e)
        raise gr.Error(str(e)) from e
    except Exception as e:
        log.error("Unexpected error:\n%s", traceback.format_exc())
        raise gr.Error(f"Something went wrong while processing this recording ({type(e).__name__}). "
                       "Please try again, or upload the Zoom transcript as well.") from e
    finally:
        for p in uploaded:  # don't keep uploads
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


with gr.Blocks(title="8x8 class quality assessor", delete_cache=(1800, 3600)) as demo:
    gr.Markdown(INTRO)
    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.File(label="Class recording (mp4, mov, …)", file_types=VIDEO_TYPES)
            url_in = gr.Textbox(label="…or a link to the recording (direct URL or Google Drive share link)",
                                placeholder="https://drive.google.com/file/d/…")
            vtt_in = gr.File(label="Zoom transcript (.vtt) — optional but recommended", file_types=[".vtt"])
            go = gr.Button("Assess the class", variant="primary")
        with gr.Column(scale=2):
            out_html = gr.HTML()
            out_json = gr.File(label="Download the assessment (JSON)")
    go.click(assess, inputs=[video_in, url_in, vtt_in], outputs=[out_html, out_json])


if __name__ == "__main__":
    user, pw = os.getenv("APP_USERNAME"), os.getenv("APP_PASSWORD")
    demo.queue(default_concurrency_limit=1, max_size=8).launch(
        # 0.0.0.0 on HF Spaces
        server_name=os.getenv("HOST", "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        auth=(user, pw) if user and pw else None,
        auth_message="This prototype processes confidential recordings; please sign in with the details provided.",
        max_file_size="2gb", show_error=True, theme=gr.themes.Soft(),
    )
