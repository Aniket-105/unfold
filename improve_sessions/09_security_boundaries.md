# Focused security review — NVIDIA Hermes

Read-only result from `nvidia/nemotron-3.5-super-vl-120b-a12b`; verified against current `server/main.py`.

- `server/main.py:37-43` explicitly allows `Origin: null` in CORS. This is currently needed by the local `file://` UI, but also permits requests from sandboxed documents that use a null origin. Keep it only for local development; serve the UI from an explicit localhost origin before removing `null` for a shared/demo deployment.
- `server/main.py:188` accepts the WebSocket before checking session existence or origin, and no session capability is required. Add explicit origin validation and an unguessable session capability before `accept()`.
- `server/main.py:287-288` leaves `LIVE_SESSIONS`/`LIVE_QUEUES` entries in process memory after disconnect.

Acceptance: a deployed UI origin can connect; an unapproved origin cannot; an invalid session capability is refused before acceptance; local file UI behavior is intentionally preserved only for dev mode.
