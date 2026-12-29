# Unfold

Unfold turns any topic, or your own notes, into a short spoken lesson with a live chalkboard. You can interrupt and ask a doubt by voice or text.

Built for the Sarvam Year-End Hackathon.

## The problem

Reading a chatbot’s wall of text is not the same as being taught. Learners need an explanation they can hear, see drawn step by step, and question, in their own language.

## What it does

- **Learn from the web, your notes, or both.** Upload PDF, DOCX, PPTX, text, Markdown or images.
- **Choose your lesson.** Pick level, language, goal, duration and teacher voice, with a voice sample.
- **Review the syllabus first.** Edit it before the lesson starts.
- **Listen and watch.** The teacher speaks while diagrams are drawn on the board.
- **Ask doubts.** Speak or type during the lesson.
- **Check yourself.** Lessons include quiz questions.

## Choose your language and voice

Before creating your syllabus:

1. Tap **Language** and pick the language you want to learn in.
2. Tap **Voice** and pick your teacher.
3. Press **Play sample** to hear the voice. The sample is always in English.
4. Set **Level**, **Goal** and **Duration**, then press **Create my syllabus**.

| Language | Audio code |
|---|---|
| English | `en-IN` |
| Hindi | `hi-IN` |
| Bengali | `bn-IN` |
| Telugu | `te-IN` |
| Marathi | `mr-IN` |
| Tamil | `ta-IN` |
| Gujarati | `gu-IN` |
| Kannada | `kn-IN` |
| Malayalam | `ml-IN` |
| Odia | `od-IN` |
| Punjabi | `pa-IN` |

| Voice | Description |
|---|---|
| Shubh (default) | Male |
| Dev | Male |
| Aparna | Female, teaching |
| Ritu | Female, teaching |
| Ishita | Female, expressive |

## Sarvam products used

| Product | Model | Used for |
|---|---|---|
| Chat completions | `sarvam-105b`, `sarvam-105b-conversations` | Syllabus, lessons, doubts and diagrams |
| Text to speech | Bulbul (`bulbul:v4-flash`) | Teacher voice and voice samples |
| Speech to text | Saaras (`saaras:v4`) | Spoken questions |
| Document AI | `sarvam-vision-v1` | Reading images and scanned PDFs |

The chat model is set by `SARVAM_CHAT_MODEL`. The example environment file uses `glm5.3` from the Sarvam Token Factory catalogue.

Web research uses [Tavily](https://tavily.com) (optional, not a Sarvam product).

## How to run

You need Python 3.10 or newer and a Sarvam API key.

1. Clone this repository and open its folder.
2. Copy `.env.example` to `.env` and add your `SARVAM_API_KEY`. Add `TAVILY_API_KEY` for live web research.
3. Start the app:

```bash
./run.sh      # macOS or Linux (use: sh run.sh if not executable)
run.bat       # Windows
```

Or run it by hand:

```bash
pip install -r requirements.txt
python -m uvicorn server.main:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000.

## How it works

1. The browser sends your topic or file to a FastAPI server.
2. The server gathers source text from your notes or the web.
3. Sarvam models write the syllabus and lesson.
4. The server lays out the board, and Bulbul speaks each part.
5. Your questions go through Saaras (if spoken) to the chat model.

API keys stay on the server, in `.env`, which Git ignores. Lessons and uploads are saved locally in `data/`.

## Project layout

```
index.html           Web app
voice-selector.js    Teacher voice picker and sample
server/              FastAPI app, lesson, diagram and research logic
tests/               Automated tests (run with: pytest)
tools/               Diagram preview tool and examples
```
