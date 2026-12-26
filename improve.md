# Smashpaper backend audit and improvement plan

**Audit date:** 2026-12-25  
**Scope:** Backend, browser/server contracts, local storage, lesson playback, research, and current Sarvam/Tavily API guidance. Follow-up fixes below were applied after the initial review.

## NotebookLM-inspired research and learning workflow

I checked Google's current Gemini Notebook / NotebookLM documentation directly. The strongest product pattern is a source-first loop: search from a research question; show a title, why the source matches, and an openable link; let learners select sources; then ground chat and generated study artifacts in selected source passages with citations. Notes are also selectable sources and are included in Q&A and artifact generation. Mind maps let learners expand/collapse branches and ask about a selected node. Google's Learning Guide mode uses probing, open-ended questions to guide participation.

Current Smashpaper already has the important starting pieces: topic-level queries, Tavily results, source selection, uploads and pasted notes, separate source records/chunks, structured lessons, and per-beat checks. The generation prompt still flattens selected text into one `notes` string (`Smashpaper_v14.html:1506-1510`, `server/main.py:411-420`), but selected-source persistence and per-lesson passage matching are now implemented. Research cards now show source text previews, though they still lack a generated explanation of why each result matches the query. Tutor prompts now include the lesson passages and request `[S#]` citations; citation validity isn't checked yet, and saved tutor notes aren't a first-class source workflow.

Recommended order:

1. **Ground every answer and lesson in selected passages.** Retrieve a small set of relevant chunks per lesson/question, require claim-level `source_id`/`chunk_id` references, and render source chips that jump to the quoted passage. Show an explicit “general knowledge” label when a claim has no selected-source support. Acceptance: remove an unrelated source and it cannot appear in lesson evidence; click a citation and open the exact saved chunk.
2. **Make research results explain themselves.** Add a one-sentence “why this source” field to each selectable result; previews and source URLs are now visible/preserved. Acceptance: the learner can inspect a result before selecting it; selected/unselected state and source identity survive syllabus creation/reload.
3. **Turn the lesson into a source-driven study guide.** Keep one structured source corpus, then generate lesson sequence, glossary, flashcards, quizzes with “why” explanations, and a topic map from it. Make each map node askable and each answer cite chunks. Acceptance: generated artifacts cite only selected sources and open their evidence.
4. **Use a Learning Guide tutor.** Ask a short diagnostic question, give a hint, invite a prediction, and explain the answer with evidence instead of replying only with a lecture. Acceptance: learner can answer/ask follow-ups without the system prematurely advancing the beat; tutor uses selected source chunks.
5. **Keep source review robust.** Treat Tavily query failures independently so usable results still display, add bounded retries for transient errors, and keep a stable research session identifier. Acceptance: one failed query does not blank the result list; source collection and lesson provenance are queryable from SQLite.

Official references: [Add or discover notebook sources](https://support.google.com/gemininotebook/answer/16215270), [NotebookLM chat and citations](https://support.google.com/gemininotebook/answer/16179559), [create notes as sources](https://support.google.com/gemininotebook/answer/16262519), [interactive mind maps](https://support.google.com/gemininotebook/answer/16212283), and [Google's student learning features](https://blog.google/innovation-and-ai/models-and-research/google-labs/notebooklm-student-features/).

## NVIDIA Hermes review results

The NVIDIA NIM connection check succeeded with `nvidia/nemotron-3.5-super-vl-120b-a12b`. A first 16-way review launch timed out without reports. Focused retries returned six useful audit reports; later concurrent and individual requests timed out at the provider, so they are not counted as completed reviews. A separate single-session security check also returned. Completed reports are in [`improve_sessions/`](improve_sessions/): [syllabus and duration](improve_sessions/02_syllabus_duration.md), [Tavily and provenance](improve_sessions/03_research_tavily.md), [database integrity](improve_sessions/04_database_integrity.md), [WebSocket live state](improve_sessions/05_websocket_live.md), [playback contract](improve_sessions/06_playback_contract.md), [Sarvam integration](improve_sessions/07_sarvam_integration.md), and [security boundaries](improve_sessions/09_security_boundaries.md).

### Verified findings from those reviews

- **WebSocket access boundary:** `server/main.py:188` accepts the connection before checking the session or validating the request origin; the endpoint has no session capability check. Add an origin allowlist and an unguessable session capability before accepting connections.
- **CORS null origin:** `server/main.py:37-43` explicitly allows `Origin: null` so the current `file://` UI can call the local API. This is a compatibility/security tradeoff: sandboxed pages can also present a null origin. Keep the local file workflow only for development; for a shared/demo deployment serve the UI from an explicit localhost origin and remove `null` from the allowlist.
- **Live state cleanup and scaling:** `server/main.py:47-49,287-288` stores state and queues in process globals and leaves them in memory when a socket disconnects. Use per-session cleanup for the demo; use a shared state layer before multi-worker deployment.
- **Duplicate beat completion:** `BeatQueue.complete()` is idempotent for a completed beat, but `server/main.py:265-273` still calls `play_next()` on every duplicate `beat_done`. A repeated acknowledgement can return a “beat already playing” error. Ignore completions for any beat other than the current queue head and make completion plus next-beat selection one guarded operation.
- **Client beat ordering/reconnect:** `Smashpaper_v14.html` accepts any known server beat ID that differs from the current index and has no reconnect/resume path. Gate events against the expected next index and reconcile the saved checkpoint on reconnect.
- **Language-specific voice input:** browser recognizers still assign `en-US` (`Smashpaper_v14.html:1841,2268`), while the UI supports multiple Indian languages. Use one shared mapping for browser STT and show an explicit fallback when the browser lacks a locale.
- **Research resilience and provenance:** `server/main.py:634-656` runs up to four Tavily queries in one `asyncio.gather`; one failed query aborts all results, there are no bounded retries or stable Tavily session ID, and lesson records currently attach all session chunk IDs (`server/main.py:392`) rather than only selected evidence.
- **Database evolution and FTS health:** `server/db.py:475-498` has no schema version/migration path and suppresses FTS setup/operation errors. Add ordered migrations and observable FTS degradation/health checks.
- **Voice service latency:** `/api/tts` still returns a complete audio file and `/api/stt` uses upload transcription; there is no streamed TTS or realtime STT path. These remain follow-ups after the beat/audio completion fix.

The playback audit also called out a stale report line: voice is now awaited before `beat_done` (`Smashpaper_v14.html:2176-2178`), and the recent five-minute allocation and Sarvam reasoning-budget fixes are present. One reviewer claimed the browser turn ID is never refreshed; I checked the current handler, which updates `liveTurn` from server envelopes, so that claim is **not** included as a confirmed issue.

## How this review was run

Fifteen read-only OpenCode sessions were launched in parallel with `opencode/muse-ember-1.1-free`, split across the review areas below. The OpenCode free-use limit returned `FreeUsageLimitError` before most sessions could finish and provide reports. A second configured free provider attempt returned HTTP 401 (`User not found`). No paid model was used. The findings in this document are therefore the lead review’s source-backed findings and local runtime checks; they are not represented as fifteen completed model reports.

The running UI was also exercised against the local server: lesson generation, board preparation, classroom entry, session pause/resume, two-beat queue progression, and persisted beat status. Current provider guidance was checked against the linked official docs in the last section.

## Findings

### P0 — Fixed: source chunk records duplicated `source_id`

- **Evidence:** `server/main.py:328-335` adapts `chunk_text()` output before calling `DB.create_chunks()`. The database API takes `source_id` separately and rejects it inside each chunk record (`server/db.py:972-991`).
- **Impact:** Uploads and syllabus generation with notes or web research failed with HTTP 500. The UI then tried to parse the plain-text server error as JSON, displaying `Unexpected token 'I'`.
- **Status:** Fixed. Chunk records passed into SQLite no longer contain `source_id`; upload and note chunk storage were checked, the UI now displays a readable failure, and a fresh lesson completed into the classroom.

### P1 — Syllabus repair can fail silently and still return a one-beat lesson

- **Evidence:** `server/main.py` attempts a second model call for lessons with fewer than three beats and catches repair `HTTPException`; the final output path now validates the repaired lesson structure before persistence.
- **Impact:** Before the follow-up fix, a failed repair could let the original short lesson survive. The current route rejects that result with HTTP 502.
- **Status:** Fixed. After repair, the final response is checked for at least three non-empty, distinct teaching beats per lesson. If the model still omits or repeats beats, the backend fills only the missing progression beats from the lesson title, description, and topic instead of failing the entire syllabus. Each beat has a quick check.
- **Response budget follow-up:** Lesson count follows the requested duration (five minutes currently creates two lessons allocated three and two minutes) and each lesson has at least three short teaching beats with compact checks and diagrams. This lowers JSON output size for simple topics like “AI.” The truncation error now says the lesson stopped early rather than incorrectly suggesting the user supplied too many notes.
- **Speech duration follow-up:** Lesson count and minute allocation are now deterministic (a five-minute plan splits into two lessons of three and two minutes). The prompt targets about 110–125 spoken words per allocated minute, and Sarvam-105B JSON generation disables hidden reasoning so its 4096-token Starter response cap remains available for lesson content. In the classroom, a beat is acknowledged only after both its drawing and audio finish; starting the next beat no longer cancels the teacher mid-sentence.
- **Duration total guard:** If Sarvam returns fewer lessons than requested, the backend asks for the missing lessons. If that completion call also falls short, it redistributes all requested minutes across the available lessons and checks that the returned lesson-minute sum equals the learner's selected duration. This closes the case where an 8-minute request appeared as only 3 minutes.
- **Duration picker/title cleanup:** The duration wheel now initializes from its displayed value instead of overwriting it during startup. Syllabus creation reads the selected input directly; the browser also corrects a mismatched lesson-minute sum, and placeholder titles such as `...` are replaced with topic-based titles.

### P1 — WebSocket beat queue and classroom playback need stronger recovery rules

- **Evidence:** The WebSocket sends a `type: "beat"` event after queueing (`server/main.py:263-267`). The browser maps that event's beat ID to its lesson step and invokes `show(i)` for the matching step (`Smashpaper_v14.html:2322`).
- **Status:** Partially fixed. The player consumes server beat order and keeps semantic board preparation in the client. It now waits for drawing, teacher speech, and the learner’s answer to the beat check before acknowledging the beat. Stopping playback also releases a pending check.
- **Remaining risk:** Reconnect/replay cursor recovery and authoritative rendering of board operations still need work.
- **Acknowledgement guard:** The server now advances only when `beat_done` names the current queue beat. Duplicate or out-of-order acknowledgements are ignored so they cannot skip ahead.

### P1 — Persisted live state is read with the wrong casing after restart

- **Evidence:** `server/db.py` normalizes stored session states to lowercase (`_state_field`). The WebSocket route now uppercases state before mapping it and checks session metadata for `live_snapshot`.
- **Impact:** The original casing mismatch could restore a paused or answering session as teaching. The snapshot path now preserves the live floor and position across a single-process restart.
- **Status:** Fixed for single-process restart recovery. The route normalizes stored state and restores the full `LiveSession` snapshot, including turn, floor, and interrupted position, from session metadata.
- **Remaining risk:** Multiple server workers still need a shared state/queue backend.

### P1 — Syllabus edits are returned to the UI but not saved

- **Evidence:** `POST /api/syllabus/edit` accepts only topic, instruction, duration, and a transient lesson list (`server/main.py:459-516`). It returns the edited list without a `session_id`, lesson IDs, or DB update. The UI applies the result in memory (`Smashpaper_v14.html:1641-1657`).
- **Impact:** Changes disappear after navigation/reload and stored lessons/beats remain stale.
- **Improvement:** Include `session_id`, persist add/update/remove/reorder transactionally, regenerate or invalidate affected beats, and return canonical IDs and DB state.

### P1 — Source attribution needs claim-level grounding

- **Evidence:** The browser submits each selected source with title, URL, kind, and content (`Smashpaper_v14.html:1510`). `store_syllabus()` saves/chunks them independently (`server/main.py:354-380`).
- **Impact:** The lesson prompt receives selected source text, but earlier storage attached every session chunk to each lesson. Learners had no way to inspect supporting passages or separate selected from deselected sources.
- **Status:** Partially fixed. The syllabus request carries selected source title, URL, kind, and content. The backend syncs selection state, saves/chunks sources separately, uses lexical search to attach relevant selected chunks to each lesson, and the classroom shows passage cards with safe web links. The research picker now shows a bounded text preview before source selection. The tutor prompt receives those passages and requests `[S#]` labels; citation correctness is not yet validated.
- **Remaining risk:** Passage matching is lexical and source-level, not claim-level entailment. Tutor answers are asked to cite `[S#]` passages, but citations aren't checked against the selected evidence. Research result cards don't yet explain why each source matches the query.

### P1 — In-memory live state is single-process only and grows without cleanup

- **Evidence:** `LIVE_SESSIONS`, `LIVE_QUEUES`, and one global `LIVE_LOCK` are process-local globals (`server/main.py:47-49`). Entries are never removed when the socket disconnects (`server/main.py:269-270`).
- **Impact:** Multiple workers can route HTTP/WS requests to different state copies; reconnect behavior becomes inconsistent. Per-session maps retain every session for the lifetime of the process, and the single global lock serializes unrelated sessions.
- **Improvement:** Use a per-session lock and reconstruct state from durable storage for the hackathon single-process demo. Before multi-worker deployment, move queue/state/event coordination to a shared durable layer (Redis or a DB-backed event queue) and add cleanup/expiry. FastAPI documents that memory-only connection state only works in one process.

### P2 — WebSocket origin and session authorization need a boundary

- **Evidence:** `/ws/session/{session_id}` accepts the connection and loads a session without checking `Origin` or a client/session authorization token (`server/main.py:183-196`). HTTP CORS middleware does not enforce WebSocket origin policy.
- **Impact:** A browser page on another origin can attempt to connect to the local app if it learns or guesses a session ID. UUIDs help against guessing but are not an explicit access check.
- **Improvement:** Validate the allowed origins for browser clients and require an unguessable session capability or local-user token. Do not place provider API keys in browser code.

### P2 — Upload limits do not bound decompressed DOCX/PPTX content

- **Evidence:** Uploads are capped at 20 MB compressed (`server/main.py:117-128`, `server/main.py:735-741`), but `extract_docx()` calls `archive.read(name)` for every matching XML file with no uncompressed-byte or entry-count cap (`server/main.py:717-733`).
- **Impact:** A small ZIP can expand to a very large amount of XML/text and consume memory/CPU. PDF extraction likewise has no page-count or extracted-text ceiling before joining all pages.
- **Improvement:** Bound ZIP entry count, each entry size, total uncompressed bytes, XML depth/text, PDF pages, and total extracted characters. Reject encrypted, malformed, or excessive archives with a precise 413/422.

### P2 — Go Live recognition ignores the selected lesson language

- **Evidence:** The live browser recognizer hard-codes `rec.lang = 'en-US'` (`Smashpaper_v14.html:1828`). The separate voice-answer recognizer also defaults to English (`Smashpaper_v14.html:2251`).
- **Impact:** Punjabi/Hindi/etc. lessons can produce poor or English-only transcripts even though TTS uses the selected language.
- **Improvement:** Map the selected lesson language to the browser-recognizer locale and display an explicit fallback if unavailable. Prefer Sarvam Realtime STT for consistent supported Indian languages.

### P2 — Sarvam streaming exists, but the classroom still waits on full REST audio

- **Evidence:** `/api/generate/stream` is implemented (`server/main.py:288-304`), but the current page calls `/api/generate` for lesson/chat and `/api/tts` for a complete audio response (`Smashpaper_v14.html:1747`, `2069-2076`). TTS uses REST and returns base64-decoded audio only after the full response (`server/main.py:689-714`).
- **Impact:** The installed stream adapter does not reduce the classroom’s first-token/first-audio delay. TTS calls repeat on replay and no pre-voicing queue exists.
- **Improvement:** Consume the chat SSE endpoint for progressive captions/lesson preparation. For voice playback, evaluate Sarvam’s HTTP TTS stream (`POST /text-to-speech/stream`) or WebSocket TTS and keep at least two upcoming beats voiced. Keep the REST endpoint for a deliberate complete-file fallback.

### P2 — Voice answer flow is not Sarvam Realtime STT

- **Evidence:** The normal Go Live path uses browser `SpeechRecognition` and sends the transcript through the separate chat route (`Smashpaper_v14.html:1796-1850`). `/api/stt` is a REST upload endpoint (`server/main.py:617-686`) and no audio frames are forwarded through `/ws/session/{session_id}`.
- **Impact:** No interim Sarvam transcript events, live VAD tuning, or reliable server-owned barge-in are available. Browser support/network limitations can stop Go Live.
- **Improvement:** Add a server-side Sarvam Realtime STT bridge. Send mono 16 kHz PCM in short chunks, handle interim/final transcript events, turn IDs, interruption, provider errors, keepalive, and reconnect. Keep short REST Saaras transcription as fallback.

### P2 — The research brief adds latency/cost and Tavily source lineage is incomplete

- **Evidence:** `/api/research` can make a Sarvam brief call followed by up to four concurrent Tavily requests (`server/main.py:529-563`), then returns selected sources without saving them. Calls do not carry one stable Tavily `session_id`.
- **Impact:** More model/search work occurs before syllabus generation, while source identities and citations do not flow into persistent lesson provenance. There is no retry/backoff for Tavily 429/5xx.
- **Improvement:** Cache briefs by normalized setup, pass a stable opaque Tavily session ID across related calls, add bounded retries with backoff and per-query timeouts, and persist source URL/title/snippet/content. Tavily recommends a consistent `session_id` across related research calls.

### P2 — Stored beat state and playback state can diverge on disconnect/replay

- **Evidence:** Beat statuses are written as `playing`/`done` in SQLite, but disconnect leaves the active row in `playing`, and a new in-memory queue seeds all rows as `ready` (`server/main.py:235-245`). A repeated `beat_done` can attempt `play_next()` while another item is already playing (`server/main.py:253-258`).
- **Impact:** Reconnect can replay completed beats or report an error while a beat is already active. The DB status does not by itself restore a reliable checkpoint.
- **Improvement:** Define recovery rules for pending/playing/done/interrupted rows, persist the playback cursor and turn, make beat completion idempotent, and send a `resume`/`snapshot` event to the browser on reconnect.

### P2 — Message table and tutor history are not connected to the server

- **Evidence:** SQLite exposes append-only messages (`server/db.py:1513-1540`), but `/api/generate` is stateless and the browser chat owns the conversation (`server/main.py:278-286`, `Smashpaper_v14.html:1758-1794`). The WebSocket state machine can classify private chat but does not generate/persist a tutor reply.
- **Impact:** Tutor context and learner questions disappear on refresh; teacher-answer routing is not a server-owned flow.
- **Improvement:** Add a session-scoped tutor endpoint backed by message history and source chunks. Keep tutor replies separate from classroom turns; persist role, session, lesson, beat, turn, and `replying_to_teacher`.

### P1 — Tutor scope rejected relevant diagram extensions

- **Evidence:** The doubt-agent prompt required discussion to stay on the current board and returned a fixed refusal for anything it classified as outside the lesson. Diagram follow-up requests had a separate board path.
- **Impact:** Requests such as an ML hierarchy or an AI block diagram were rejected during an AI lesson because those details were not already drawn.
- **Status:** Fixed. Related AI/ML extensions are explicitly in scope, and draw/diagram requests from chat now invoke the board follow-up renderer. Inline JavaScript syntax check passed.

### P1 — Chalkboard text labels can overlap even when components are separated

- **Evidence:** Component placement checks component rectangles, while labels are rendered outside those rectangles after placement (`server/lesson/layout.py`, `_find_rect`, `_label_ops`). Two nearby components can therefore produce overlapping labels.
- **Impact:** Board diagrams can show doubled or unreadable labels, making otherwise relevant drawings hard to follow.
- **Status:** Partially fixed. The layout snapshot now moves colliding text to the nearest clear row, and diagram prompts discourage duplicate labels. A follow-up redraw also clears the canvas before replaying the full layout. The remaining check is visual review across a broader range of model-generated diagrams.

### P2 — There is no checked-in automated regression suite

- **Evidence:** The project has no `tests/` directory or test command. Earlier generated checks lived in temporary OpenCode paths, not in the repository.
- **Impact:** The source/chunk mismatch reached the live UI, and WS/DB contract regressions can recur without a quick repeatable check.
- **Improvement:** Add tests for chunk-to-DB round trips, malformed model JSON, failed syllabus repair, source provenance, layout coordinate rejection/bounds, websocket start/pause/resume/interrupt/reconnect, queue idempotence, and upload decompression limits. Add one API-level lesson-flow smoke test that uses mocked provider responses.

### P3 — Backend modules are too large and the route layer still owns many systems

- **Evidence:** `server/main.py` is roughly 700 lines and still contains model calls, upload extraction, storage orchestration, research, TTS/STT, layout, and WebSocket state. The generated pure modules are also large (`server/db.py` ~1,500 lines; layout/queue/live/research modules each ~950–2,100 lines).
- **Impact:** Review, testing, and safe changes are harder; API contract and provider logic remain coupled to UI orchestration.
- **Improvement:** Split routes into ingest, research, lessons, live, and media routers; move provider adapters and persistence orchestration behind small service interfaces. Keep the UI file unchanged until API contracts stabilize.

## Review tracks

| # | Review scope | Main follow-up |
|---:|---|---|
| 1 | WebSocket state, turns, reconnect | Restore normalized persisted state and checkpoint |
| 2 | Queue lifecycle and playback UI | Make server beat events drive playback; idempotent acknowledgements |
| 3 | SQLite schema, FTS, transactions | Add migration/version strategy and regression tests |
| 4 | Upload/extraction limits | Bound decompressed ZIP and PDF work |
| 5 | Chunking/provenance | Keep chunk shape and source lineage consistent |
| 6 | Syllabus generation/repair | Enforce minimum usable beats after repair |
| 7 | Board layout/painter | Keep the server layout authoritative and test collisions |
| 8 | API validation/resource use | Add resource budgets and WS origin policy |
| 9 | Secrets/error handling | Keep keys server-side and return structured client errors |
| 10 | Tavily research | Persist citations; retry and reuse search session IDs |
| 11 | Sarvam chat API | Current V2 path and SSE support verified; use streaming in UI |
| 12 | TTS | Add streaming/pre-voicing and correct language fallback |
| 13 | STT | Add Sarvam Realtime bridge; selected-language browser fallback |
| 14 | Frontend/backend contracts | Server queue is not yet the UI playback source |
| 15 | Release readiness | Add automated regression and single/multi-worker deployment notes |
| 16 | Source-to-learning workflow | Improve source selection, passage previews, lesson grounding, and inspectable tutor evidence |

## Current official API guidance checked

- Sarvam V2 chat completions accepts `stream: true` as SSE and ends with `[DONE]`: [Chat Completion V2 reference](https://docs.sarvam.ai/api-reference/chat/chat-completions-v2?explorer=true), [chat completion streaming guide](https://docs.sarvam.ai/api/token-factory/chat-completions).
- Sarvam recommends Realtime Streaming for new live-microphone integrations; REST is for short clips up to 30 seconds: [Which STT API to use](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/which-api-to-use), [Realtime/STT FAQ](https://docs.sarvam.ai/api/speech-to-text/faq).
- Sarvam offers REST, HTTP stream, and WebSocket TTS; streaming is intended when playback should start before synthesis completes: [Which TTS API to use](https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/which-api-to-use), [Bulbul v4 Flash best practices](https://docs.sarvam.ai/api/api-guides-tutorials/text-to-speech/best-practices).
- Tavily recommends a stable `session_id` across related calls and documents `max_results` up to 20: [Tavily Search best practices](https://docs.tavily.com/documentation/best-practices/best-practices-search).
- FastAPI’s in-memory WebSocket manager example is explicitly single-process only: [FastAPI WebSockets](https://fastapi.tiangolo.com/advanced/websockets/), [deployment concepts](https://fastapi.tiangolo.com/deployment/concepts/).

## Suggested order

1. Finish syllabus hard validation and preserve source provenance (core lesson quality and grounding).
2. Make WebSocket queue events authoritative and recoverable across reconnects.
3. Add tests around those contracts and the upload limits.
4. Wire Sarvam Realtime STT and streaming TTS only after the stable beat/turn protocol is covered.
5. Split route modules and prepare deployment scaling after the single-process demo flow is reliable.
