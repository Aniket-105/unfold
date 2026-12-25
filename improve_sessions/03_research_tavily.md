**Confirmed current issues**

1. `server/main.py:634-656` Tavily: `asyncio.gather` propagates the first `httpx.HTTPStatusError` from `raise_for_status()`, so one failing query aborts all up-to-4 concurrent searches; no retries/backoff for 429/5xx, no per-query isolation or per-query timeouts. Impact: transient Tavily errors return HTTP 502 with no partial results. No stable Tavily `session_id` is sent (`server/main.py:638-640`), contrary to Tavily's guidance.

2. `server/main.py:651-652` Tavily sources are returned but never persisted â€” no `DB.create_source`/`DB.create_chunks` for web results in `research()`. Impact: web sources exist only in the response; if not round-tripped via `/api/syllabus`, lineage is lost.

3. `server/main.py:387,392` source lineage: `source_chunk_ids=DB.list_chunks(session["id"])` attaches every chunk of the session to every lesson, not the sources actually used. Impact: lesson provenance is session-wide, not source-accurate; per-claim citations can't trace to exact sources.

**Fixes verified** (current code)
- Chunk `source_id` duplication fixed: `text_chunks` strips `source_id` before `DB.create_chunks` (`server/main.py:342-349`).
- Syllabus hard validation enforces â‰¥3 distinct non-empty beats before persistence (`server/main.py:477-530`).
- WebSocket restores uppercased normalized state + `live_snapshot` across restart (`server/main.py:203-216,262-264`).

**Top two next actions**

1. Make Tavily resilient and session-bound: per-query try/except returning partial results, bounded retries with backoff for 429/5xx, per-query timeouts, stable opaque Tavily `session_id` across related calls, and persist Tavily sources in `research()` via `DB.create_source`/`DB.create_chunks`. Acceptance: one 429'd query still returns 200 with other sources; repeated calls reuse one Tavily session_id; Tavily sources appear in `DB.list_sources`.

2. Scope lesson chunk lineage to used sources: in `store_syllabus`, build `chunk_ids` only from chunks of the sources actually selected for the lesson. Acceptance: lesson `source_chunk_ids` equals the union of chunks of exactly that lesson's sources, verifiable via `DB.list_chunks` filtered by source.