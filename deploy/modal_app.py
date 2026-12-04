"""Host the Gradio app on Modal.

uv run --with modal modal deploy deploy/modal_app.py
Needs a Modal secret "class-quality" with OPENAI_API_KEY, GROQ_API_KEY, APP_USERNAME, APP_PASSWORD.
"""

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PORT = 7860

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "wamerican")  # wamerican: word list for the name filter
    .pip_install_from_requirements(str(ROOT / "deploy" / "requirements.txt"))
    .pip_install("gradio==6.33.0")
    .env({
        "LLM_PROVIDER": "openai", "LLM_MODEL": "gpt-5-mini", "LLM_REASONING_EFFORT": "medium",
        "LLM_MAX_TOKENS": "12000", "LLM_BUDGET_USD": "2", "ASR_PROVIDER": "groq",
        "HOST": "0.0.0.0", "PORT": str(PORT), "GRADIO_ANALYTICS_ENABLED": "False",
        "SESSION_STORE": "modal",
    })
    .add_local_file(str(ROOT / "app.py"), "/app/app.py")
    .add_local_dir(str(ROOT / "class_quality"), "/app/class_quality", ignore=["**/__pycache__"])
)

app = modal.App("class-quality", image=image)


@app.function(
    secrets=[modal.Secret.from_name("class-quality")],
    cpu=2, memory=4096,
    max_containers=1,          # Gradio keeps session state in one process
    scaledown_window=300,      # shut down after 5 idle minutes
    timeout=3600,
)
@modal.concurrent(max_inputs=50)
@modal.web_server(PORT, startup_timeout=120)
def web():
    subprocess.Popen(["python", "app.py"], cwd="/app")
