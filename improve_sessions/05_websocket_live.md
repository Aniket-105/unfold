Confirmed issues (current code):
- server/main.py:188-196 â€” `accept()` runs before any Origin or session-token check; CORS excludes WebSockets. Any origin that guesses a session ID can join a live class.
- server/main.py:287-288 (globals at 47-49) â€” `WebSocketDisconnect` returns without deleting `LIVE_SESSIONS`/`LIVE_QUEUES`; state grows unbounded per process and reconnect reuses stale copies.
- server/main.py:265-273 â€” `beat_done` is not idempotent: `queue.complete` + `play_next` with no in-flight guard, so a duplicate `beat_done` can double-advance; DB status diverges from the queue head.

Verified fixes:
- server/main.py:206-216 â€” state restore uppercases DB state and loads `live_snapshot` metadata; no casing mismatch on restart.
- server/live/session.py:1670-1701 â€” `from_snapshot` restores turn, floor, paused_from, and interrupted position for reconnect recovery.
- server/live/session.py:1613-1634 â€” `_check_tags` enforces session_id match and current turn_id on every event; stale/future turns rejected.
- server/main.py:259-264 â€” state and `live_snapshot` persisted to SQLite on every event.

Top two next actions:
1. Authorize WS (Origin + session capability) before `accept()`, and purge per-session entries on disconnect. AC: unauthorized WS refused pre-accept; disconnect removes `LIVE_SESSIONS`/`LIVE_QUEUES`; reconnect rebuilds from snapshot.
2. Make `beat_done` idempotent with a persisted playback cursor. AC: duplicate `beat_done` does not advance the queue; reconnect restores the playing beat and op position; DB status matches queue head.