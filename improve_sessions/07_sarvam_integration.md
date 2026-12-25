Confirmed issues (verified in server/main.py):

- server/main.py:772-798 â€” TTS is REST-only (/text-to-speech); full base64 audio is returned only after synthesis completes. No streaming/pre-voicing queue, so first-audio delay isn't reduced and replay re-synthesizes.
- server/main.py:700-730 â€” STT is REST upload only (saaras:v4, 20 MB cap). No Sarvam Realtime STT bridge, no interim transcripts/VAD/server barge-in over /ws/session/{session_id}.
- server/main.py:732-769 â€” /api/beats truncates draft JSON to [:14000]/[:3000] with no truncation-safe recovery beyond safe_json; a Sarvam 4096-token JSON cap mid-response becomes a 502.

Verified fixes already in code:

- server/main.py:342-349 â€” text_chunks() strips source_id from records before DB.create_chunks() (P0 duplicate key fixed).
- server/main.py:448-530 â€” syllabus repair plus local fallback guarantees â‰¥3 distinct, non-empty beats per lesson.
- server/main.py:138-145 â€” reasoning_effort=None for sarvam-105b JSON mode; max_tokens=4096 keeps the response cap available for lesson content.

Top two next actions:

1. Stream TTS (Sarvam HTTP/WebSocket TTS or a two-beat pre-voicing queue) for classroom beats. Acceptance: beat audio finishes before the next beat starts, first-audio delay is measurably lower than REST-only, REST /api/tts remains the complete-file fallback.
2. Sarvam Realtime STT bridge on /ws/session/{session_id} (mono 16 kHz PCM chunks, interim/final, interruption, reconnect) with /api/stt fallback. Acceptance: Go Live transcribes in the selected lesson language with interim events and server-owned barge-in; browser rec.lang='en-US' hard-code removed.