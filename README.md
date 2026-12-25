# Smashpaper

Smashpaper keeps the existing single-page UI and runs it through a small local FastAPI server. Sarvam credentials stay on the server.

## Run locally

1. Install Python 3.11 or newer.
2. From this folder, install the packages with `python -m pip install -r requirements.txt`.
3. Add your `SARVAM_API_KEY` to `.env` (copy `.env.example` first if `.env` does not exist). You can get a key from the [Sarvam dashboard](https://dashboard.sarvam.ai/). The starter configuration uses `sarvam-105b` for lessons, `sarvam-105b-conversations` for chat, and `bulbul:v4-flash` for speech.
4. Start the app with `python -m uvicorn server.main:app --reload`.
5. Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

Web research uses Tavily. Add `TAVILY_API_KEY` to `.env` to enable “The internet” and “Both”; otherwise choose “My notes”. The app can extract text from TXT, Markdown, DOCX, PPTX, and text-based PDFs. Scanned PDF OCR and Sarvam realtime speech recognition are not wired yet. “Go Live” uses browser speech recognition; quiz voice answers use Saaras v4 when the Sarvam key is configured. Sarvam voice playback falls back to browser speech if TTS is unavailable. Lesson sessions, sources, extracted chunks, lessons, beats, and messages are stored in `data/smashpaper.db`; uploaded files are stored under `data/uploads/`.

## API

- `GET /api/health` reports whether Sarvam and web research credentials are configured.
- `POST /api/upload` extracts text from a supported file.
- `POST /api/research` runs an optional Tavily search.
- `POST /api/syllabus` generates the selected lesson plan.
- `POST /api/syllabus/edit` applies model-proposed add, remove, update, and move operations while preserving total duration.
- `POST /api/generate` powers chalkboard drawing prompts and private chat.
- `POST /api/generate/stream` streams Sarvam text deltas as server-sent events.
- `POST /api/board/layout` turns semantic board actions into positioned painter operations.
- `WS /ws/session/{session_id}` synchronizes lesson state, playback beats, interruptions, and pause/resume.
- `POST /api/tts` returns Sarvam generated speech audio.
- `POST /api/stt` transcribes a short recorded answer with Saaras v4.

Board models return semantic components and named slots; the server chooses their positions. The live socket persists floor state and orders stored beats. The browser still performs speech playback and voice capture, while audio transcription uses the REST Saaras v4 endpoint. Do not commit `.env` or files under `data/`.

## Hackathon fit

Smashpaper fits Sarvam's **Learn a New Skill** track: the learner picks a topic and gets a tutor with a generated lesson plan, voice, diagrams, and follow-up questions. The code uses Sarvam 105B, Saaras v4, and Bulbul v4 Flash.

The [official hackathon page](https://www.sarvam.ai/year-end-hackathon) says final submission instructions will be shared on Discord. Its [FAQ](https://www.sarvam.ai/year-end-hackathon/faq) lists the event window as Dec 25, 2026 at 12 AM IST through Dec 30, 2026 at 12 AM IST; registration is closed. The public GitHub repo, daily commits, working demo, README, and project progress updates contribute to the leaderboard, which is 10% of the final score. Judges review the remaining 90%.
