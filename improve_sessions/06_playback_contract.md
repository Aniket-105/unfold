Confirmed issues (current code, read-only audit):

1. improve.md:28-32 is stale: it claims speech is not awaited, but Smashpaper_v14.html:2176 `await speechDone` precedes `beat_done` â€” drawing and audio both complete before ack. Document is wrong; code is fixed.

2. Smashpaper_v14.html:2340: WebSocket `beat` handler calls `show(next)` for any server beat with no ordering or idle gate. `show()` wipes the board at 2170 before `run` abort guards apply, so a late/duplicate server beat can wipe mid-speech. Impact: client/server progression races; wrong step shown.

3. Smashpaper_v14.html:2331: `liveTurn` is never incremented client-side, so start/pause/resume/beat_done all send turn_id 0. Impact: no turn-based ordering.

4. Smashpaper_v14.html:2141, 2255, 2268: recognizers/STT hard-code English (`en-US`, fallback `unknown`). Impact: non-English lessons get English-only voice.

5. Smashpaper_v14.html:2341: `onclose` only clears `liveReady`; no reconnect snapshot/resume, pending queue dropped, `liveAcked` unreconciled. Impact: cursor lost on reconnect.

Verified fixes already in code: `beat_done` idempotent via `liveAcked` (2177); `run` token aborts in-flight draw/speak (2122, 2135).

Top two next actions:
1. Gate server beats: accept only `next === idx+1` when `!busy`; increment `liveTurn` per client message (2331). AC: late/duplicate beats ignored, no mid-speech wipe, turn_id increments.
2. Reconnect recovery: on reopen, send snapshot/resume with last beat_id/beat_index/op_index, resend pending, reconcile `liveAcked`. AC: classroom resumes at last acknowledged beat without replaying completed beats.