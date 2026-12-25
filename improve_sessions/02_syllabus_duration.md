Confirmed current issues (file:line â€” impact):

1. Smashpaper_v14.html:1841 and :2268 â€” Go Live and quiz voice recognizers hard-code `rec.lang = 'en-US'`; Punjabi/Hindi/etc. lessons get English-only transcripts although TTS maps the lesson language (Smashpaper_v14.html:2083-2084).
2. Smashpaper_v14.html:1641-1657 / server/main.py:542-600 â€” `POST /api/syllabus/edit` returns an edited list but takes no `session_id` and persists nothing; edits vanish on reload (improve.md:41-46 still accurate).
3. server/main.py:473-474 â€” a failed syllabus repair is silently swallowed; impact is contained because local fallback beats complete the plan at :477-530.

Fixes verified against current code:

- server/main.py:412-414 with :533-535 â€” duration split is deterministic and enforced (5 min â†’ [3,2] min lessons; model-supplied minutes overridden).
- Smashpaper_v14.html:2168-2178 â€” `show()` awaits `speechDone` before sending `beat_done`; `liveAcked` makes acks idempotent (:2177). The voice/progression race reported in improve.md:26-31 no longer exists.
- Smashpaper_v14.html:2340 â€” WebSocket `beat` events drive `show(next)`; server queue is authoritative for playback.
- server/main.py:477-530 â€” every lesson ends with â‰¥3 distinct, non-duplicate beats.

Top two next actions:

1. Persist syllabus edits â€” `POST /api/syllabus/edit` writes session/lesson/beat rows transactionally and returns canonical IDs; UI applies persisted state. Acceptance: edits survive reload; DB minute total stays equal to the requested duration.
2. Map lesson language to browser STT at Smashpaper_v14.html:1841 and :2268 using the TTS language map at :2083-2084, with an explicit unavailable-locale fallback. Acceptance: Go Live and quiz voice answer transcribe in the lesson language where supported.