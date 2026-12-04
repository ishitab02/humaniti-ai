"""Gradio app. Run with: uv run python app.py"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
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
HEADER = """
<header class="cq-hero">
  <div class="cq-eyebrow">8x8 academic quality review</div>
  <h1>How good was this class?</h1>
  <p>Upload a recorded chess class and get a grade from Poor to Excellent, scored on the six things 8x8's own
  assessors look for, with timestamps for every point.</p>
</header>
"""

EMPTY = """
<div class="cq-empty">
  <div class="cq-board" aria-hidden="true">""" + "".join(f"<i class='{'d' if (r + c) % 2 else ''}'></i>"
                                                        for r in range(4) for c in range(4)) + """</div>
  <h2>Your review will appear here</h2>
  <p>Add the class recording on the left, plus its Zoom transcript if you have it, then select
  <b>Review this class</b>. It takes 1 to 3 minutes.</p>
  <ul>
    <li>A grade with a confidence level</li>
    <li>What went well and what to improve</li>
    <li>Six rubric scores, each with timestamped evidence</li>
  </ul>
</div>
"""

FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
         '<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700'
         '&family=JetBrains+Mono:wght@500;600&family=Public+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">')

# always render in light mode so the report looks the same for everyone
FORCE_LIGHT = """() => {
  const u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') { u.searchParams.set('__theme', 'light'); window.location.replace(u.href); }
}"""

APP_CSS = """
:root{--ink:#1c2321;--muted:#5e6a64;--moss:#5b7f4a;--moss-dark:#476a38;--sq:#e4ead8;--rule:#dce2d8}
.gradio-container{max-width:1240px !important;margin:0 auto !important;background:#eef1ec !important}
body,gradio-app{background:#eef1ec !important}
footer{display:none !important}
.cq-hero{padding:34px 4px 18px}
.cq-hero h1{font-family:'Bricolage Grotesque',sans-serif;font-size:44px;font-weight:700;letter-spacing:-.025em;
  line-height:1.05;margin:6px 0 10px;color:var(--ink)}
.cq-hero p{max-width:640px;font-size:16.5px;color:#3a4440;margin:0}
.cq-eyebrow{font-size:12px;letter-spacing:.1em;text-transform:uppercase;font-weight:600;color:var(--moss)}
.cq-panel{background:#fff !important;border:1px solid var(--rule) !important;border-radius:14px !important;
  padding:18px !important;gap:14px !important}
.cq-panel .cq-step{font-family:'Bricolage Grotesque',sans-serif;font-size:18px;font-weight:650;color:var(--ink)}
.cq-note{font-size:12.5px;color:var(--muted);line-height:1.5}
#cq-go{background:var(--moss) !important;border:none !important;color:#fff !important;font-weight:600 !important;
  font-size:16px !important;padding:12px !important;border-radius:10px !important}
#cq-go:hover{background:var(--moss-dark) !important}
#cq-go:focus-visible{outline:3px solid #b9cba6 !important;outline-offset:2px}
.cq-empty{background:#fff;border:1px dashed #c7d1c0;border-radius:14px;padding:44px 40px;color:var(--ink)}
.cq-empty h2{font-family:'Bricolage Grotesque',sans-serif;font-size:24px;font-weight:650;margin:18px 0 8px;color:var(--ink)}
.cq-empty p,.cq-empty li{color:#3a4440;font-size:15px}
.cq-empty ul{margin:12px 0 0 18px;padding:0}
.cq-board{display:grid;grid-template-columns:repeat(4,22px);border:1px solid var(--rule);width:max-content}
.cq-board i{width:22px;height:22px;background:var(--sq)}
.cq-board i.d{background:var(--moss)}
.cq-empty,.cq{opacity:1 !important}
.prose:has(.cq),.prose:has(.cq-empty){opacity:1 !important}
@media(max-width:760px){.cq-hero h1{font-size:32px}.cq-empty{padding:28px 22px}}
"""

THEME = gr.themes.Base(
    primary_hue=gr.themes.Color(c50="#f1f5ec", c100="#e4ead8", c200="#cfd9c0", c300="#b9cba6", c400="#8fae78",
                                c500="#5b7f4a", c600="#476a38", c700="#3a5730", c800="#2f4627", c900="#24361e",
                                c950="#18240f"),
    neutral_hue="stone", radius_size="md",
    font=[gr.themes.GoogleFont("Public Sans"), gr.themes.Font("system-ui"), gr.themes.Font("sans-serif")],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), gr.themes.Font("ui-monospace"), gr.themes.Font("monospace")],
)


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
            return html, gr.update(value=str(json_path), visible=True)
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
        for p in uploaded:  # delete uploads
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


with gr.Blocks(title="8x8 class quality review", delete_cache=(1800, 3600)) as demo:
    gr.HTML(HEADER)
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes="cq-panel"):
            gr.HTML('<div class="cq-step">The class</div>')
            video_in = gr.File(label="Recording (mp4, mov, webm, or audio)", file_types=VIDEO_TYPES)
            url_in = gr.Textbox(label="Or paste a link to it", placeholder="Google Drive share link or direct URL")
            vtt_in = gr.File(label="Zoom transcript (.vtt), recommended", file_types=[".vtt"])
            go = gr.Button("Review this class", elem_id="cq-go")
            gr.HTML('<div class="cq-note">With a Zoom transcript a review takes 1 to 3 minutes, and it knows who '
                    "is speaking. Without one, the audio is transcribed first, which takes longer. The recording "
                    "is deleted after processing, video frames stay on this server, and names are replaced "
                    "before any text reaches the language model.</div>")
        with gr.Column(scale=7):
            out_html = gr.HTML(EMPTY)
            out_json = gr.File(label="Download the review (JSON)", visible=False)
    go.click(assess, inputs=[video_in, url_in, vtt_in], outputs=[out_html, out_json])


class _Sessions(dict):
    """Gradio's login sessions, mirrored to a Modal Dict so a login survives the app restarting after idle time."""

    def __init__(self, store):
        super().__init__()
        self.store = store
        self.pool = ThreadPoolExecutor(max_workers=2)

    def _call(self, fn, *args):
        # Modal's client refuses to block inside Gradio's event loop, so run it on a worker thread
        try:
            return self.pool.submit(fn, *args).result(timeout=10)
        except Exception as e:
            log.warning("Session store call failed: %s", e)
            return None

    def __setitem__(self, token, user):
        super().__setitem__(token, user)
        self._call(self.store.put, token, user)

    def get(self, token, default=None):
        if token is None:
            return default
        if super().__contains__(token):
            return super().get(token)
        user = self._call(self.store.get, token)
        if user is not None:
            super().__setitem__(token, user)
        return default if user is None else user

    def __contains__(self, token):
        return self.get(token) is not None

    def __getitem__(self, token):
        user = self.get(token)
        if user is None:
            raise KeyError(token)
        return user

    def __delitem__(self, token):
        super().pop(token, None)
        self._call(self.store.pop, token)


def _session_store():
    if os.getenv("SESSION_STORE") != "modal":
        return None
    try:
        import modal
        return modal.Dict.from_name("class-quality-sessions", create_if_missing=True)
    except Exception as e:
        log.warning("Session store unavailable, logins will not survive restarts: %s", e)
        return None


if __name__ == "__main__":
    user, pw = os.getenv("APP_USERNAME"), os.getenv("APP_PASSWORD")
    store = _session_store() if user and pw else None
    if store is not None:
        # install the shared sessions as Gradio creates its server, before the first request arrives
        from gradio.routes import App
        _create_app = App.create_app

        def _create_app_with_sessions(*args, **kwargs):
            server = _create_app(*args, **kwargs)
            server.cookie_id = hashlib.sha256(f"cookie:{pw}".encode()).hexdigest()[:32]
            server.tokens = _Sessions(store)
            log.info("Login sessions are kept in a Modal Dict")
            return server

        App.create_app = staticmethod(_create_app_with_sessions)
    demo.queue(default_concurrency_limit=1, max_size=8).launch(
        # 0.0.0.0 on HF Spaces
        server_name=os.getenv("HOST", "0.0.0.0" if os.getenv("SPACE_ID") else "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        auth=(user, pw) if user and pw else None,
        auth_message="8x8 class quality review. Sign in with the details from the submission.",
        max_file_size="2gb", show_error=True,
        theme=THEME, css=APP_CSS, head=FONTS, js=FORCE_LIGHT,
    )
