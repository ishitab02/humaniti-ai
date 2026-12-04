# 8x8 class quality assessor

A small web app that watches a recorded 8x8 chess class and grades it Poor, Average, Good or Excellent. Every point in the review comes with a timestamp, so you can go back to the recording and check it.

**Live app:** https://ishitab02--class-quality-web.us-east.modal.run. The login is in the submission form. To run it yourself, follow the setup below.

## How it works

You upload the recording, and ideally the Zoom transcript (`.vtt`) that comes with it. Then:

1. **Transcript.** If there is a Zoom transcript I use it, because it has speaker names. If not, the audio is transcribed with Whisper. Each speaker is tagged as the teacher, a child, or a shared video playing.
2. **Measured signals.** Plain code, no AI. It works out how much of the talking the teacher does, how often the conversation switches between teacher and children, how many children speak, how often the teacher uses their names, long silences and what was said just before them, how soon revision starts, and whether there is a greeting, homework, recap and goodbye. Everything keeps its timestamp.
3. **Visual checks.** I sample a frame every 30 seconds and run face detection and an 8x8 logo match with OpenCV, on the server. Only frames where the transcript says the teacher is talking count, so a child's face on screen does not get credited to the teacher. Frames never go to any AI service.
4. **Scoring.** A language model (gpt-5-mini) reads the transcript, with names replaced by Teacher, Child 1, Child 2 and so on, alongside the signals. It scores six areas taken from what 8x8's assessors wrote in their feedback: opening and rapport, engaging each child, energy and warmth, flow and pacing, closing and homework, and setup. Each area is scored 1 to 4 against written descriptions and has to cite timestamps.
5. **Grade.** The six scores are weighted into one number, and fixed cut-offs turn that into a grade. If the teacher's face or the 8x8 background is basically missing, the class is graded Poor, because that is how 8x8's assessors filed those cases.

Why it is built this way:

- Ten labelled classes is far too few to train a model on. It would learn who the teachers are, not what a good class looks like. So the assessors' written feedback became the rubric, and the labelled classes are used for two things only: showing what a typical class of each grade looks like, and measuring accuracy.
- Things that can be counted are counted in code: turn-taking, silences, camera. Things that need judgement, like whether the teacher handled a moment warmly, are left to the language model, and it has to point at the moment.
- The recordings show children, so the video and audio are processed on the server, only the transcript text (with names replaced) and the numbers go to the model, and uploads are deleted afterwards.

## Results

Tested on the 10 labelled classes, leaving each one out of the reference data while it was graded, and run twice. Details of every run, including the ones that failed, are in [eval/RESULTS.md](eval/RESULTS.md).

| | |
|---|---|
| Exact grade | 70% (7 of 10) |
| Within one grade | 80% |
| Assessor's points that the review also raises | 81% of 45 |
| Cost and time per class | about $0.012 and 1 to 2 minutes |

It gets both Excellent classes right, and they score clearly above everything else. Both Average classes and both "quality issue" classes are right too.

It gets both Weak classes wrong and calls them Good. For one of them the review lists every complaint the assessor made, so it sees the problems. The deciding issue was a cold, flat tone of voice, and that barely shows in a transcript. I tried measuring pitch and loudness for this and it did not help.

Things I tried and dropped: a local 20B model for the scoring (it could not separate the middle grades), showing the model the assessors' graded comments as examples (results got worse), and the voice pitch analysis.

## Setup

### 1. Install uv and ffmpeg

[uv](https://docs.astral.sh/uv/) manages Python and the packages. It downloads Python 3.12 for you if you do not have it. ffmpeg reads the audio and video.

```bash
# macOS
brew install uv ffmpeg

# Ubuntu or Debian
curl -LsSf https://astral.sh/uv/install.sh | sh
sudo apt install ffmpeg

# Windows
winget install astral-sh.uv Gyan.FFmpeg
```

### 2. Get the code and install the packages

```bash
git clone https://github.com/ishitab02/humaniti-ai.git
cd humaniti-ai
uv sync
```

For speech-to-text on your own machine instead of through an API, add `--extra local-asr` on an Apple Silicon Mac or `--extra cpu-asr` anywhere else.

### 3. Add your API keys

```bash
cp .env.example .env
```

Then open `.env` and fill in:

| Setting | What to put |
|---|---|
| `LLM_PROVIDER` | `openai` (what the hosted app uses), `groq` or `ollama` |
| `LLM_MODEL` | `gpt-5-mini` for OpenAI |
| `OPENAI_API_KEY` | your OpenAI key, from platform.openai.com |
| `GROQ_API_KEY` | a free Groq key, from console.groq.com. Used to transcribe recordings that come without a Zoom transcript |
| `ASR_PROVIDER` | `groq`, or `mlx` / `faster-whisper` if you installed local speech-to-text in step 2 |
| `LLM_BUDGET_USD` | optional. A hard spending limit in dollars, for example `1` |
| `APP_USERNAME`, `APP_PASSWORD` | leave empty to run without a login |

The other settings can stay as they are. One class costs about $0.012 with gpt-5-mini.

### 4. Run it

```bash
uv run python app.py
```

Open http://127.0.0.1:7860, upload a class recording and its Zoom transcript if you have it, and select **Review this class**. A review takes 1 to 3 minutes.

### Running without an API key

You can use [Ollama](https://ollama.com) instead. Set `LLM_PROVIDER=ollama` and `LLM_MODEL=gpt-oss:20b` in `.env`, then start Ollama with a larger context, since a transcript is 10 to 15k tokens and the default cuts it off without warning:

```bash
OLLAMA_CONTEXT_LENGTH=32768 ollama serve &
ollama pull gpt-oss:20b
```

It works, but the results are less accurate than with gpt-5-mini and a review takes several minutes.

### Tests

```bash
uv run --group dev pytest
```

### Re-running the evaluation

This needs the class recordings, which are not in this repo because they are confidential. Set `CLASS_QUALITY_DATA_DIR` to the unzipped `class recordings` folder and run:

```bash
uv run python scripts/study_dataset.py               # signals per class
uv run python scripts/build_reference.py             # typical values per grade
uv run python scripts/evaluate.py --name full        # grade every labelled class
uv run python scripts/analyze_eval.py full --write   # write eval/RESULTS.md
```

## Hosting

The app runs on [Modal](https://modal.com) in a single container (2 CPUs, 4 GB). It starts when someone opens it and shuts down after 5 minutes of no use, so it costs nothing while idle. The first visit after a quiet spell takes 15 to 20 seconds to load. Logins are kept in a Modal Dict, so people stay signed in across restarts.

```bash
uv run --with modal modal token new
uv run --with modal modal secret create class-quality \
  OPENAI_API_KEY=... GROQ_API_KEY=... APP_USERNAME=... APP_PASSWORD=...
uv run --with modal modal deploy deploy/modal_app.py
```

The scoring uses OpenAI's gpt-5-mini. Speech-to-text, which only runs when there is no Zoom transcript, uses Groq's Whisper, which is free. I would have used Groq for the scoring too, but its free tier allows 8,000 tokens a minute and one class needs about 18,000. The model, the token limit, a $2 spending cap and the speech-to-text provider are set in `deploy/modal_app.py`.

`deploy/build_space.sh` builds a Hugging Face Space instead, but Hugging Face now charges for Gradio Spaces.

## Where things are

| Path | |
|---|---|
| `app.py` | the web app (Gradio) |
| `class_quality/transcript.py` | reads Zoom transcripts and works out who is the teacher |
| `class_quality/features.py` | the measured signals |
| `class_quality/visual.py` | frame sampling, face detection, 8x8 logo matching |
| `class_quality/privacy.py` | replaces names before text is sent to the model |
| `class_quality/rubric.py` | the six areas, their weights and the grade cut-offs |
| `class_quality/judge.py` | the prompt, checking cited timestamps, grade and confidence |
| `class_quality/llm.py` | one client for OpenAI, Groq and Ollama, with the spending cap |
| `class_quality/asr.py` | speech-to-text when there is no transcript |
| `class_quality/report.py` | the review page |
| `scripts/` | data study, evaluation, and the pitch experiment that did not work |
| `deploy/` | Modal and Hugging Face deployment |

## Limitations

- Ten labelled classes is a small sample. One class is 10 percentage points of accuracy, and the cut-offs could move with more data.
- Tone of voice is the main blind spot, which is why both Weak classes come out too high.
- Zoom's transcripts are automatic and garble Malayalam, Hindi and Tamil mixed into English. The model is told not to blame the teacher for that, but some meaning is lost.
- Without a Zoom transcript, who said what is guessed, so the talk-share and turn-taking numbers are left out of the review.
- The visual checks are rough. A child's face can be counted as the teacher's when the transcript timing and Zoom's speaker switching disagree, and the logo match only knows the backgrounds in the sample. Short camera-off moments between samples, and blurry video, are not caught.
- Names are replaced if they match a Zoom display name, appear in a greeting like "hello X", or are capitalised words that are not English. A name that is also an English word can still get through.
- A class that lands right on a cut-off can get a different grade on another run. The score itself barely moves (standard deviation 0.05).
- The rubric reflects one assessor team's priorities, worked out from ten short comments.
