Confirmed current issues (server/db.py):

1. No schema migration/versioning. `_ensure_schema` returns as soon as `sessions` exists (db.py:475-484); no `PRAGMA user_version`, migrations table, or ALTER path. Impact: existing databases never receive schema changes; evolution requires deleting the file. (Tracks improve.md track #3.)

2. FTS5 failures silently swallowed. The virtual-table create error is ignored (db.py:487-491) and `_fts_execute` swallows every `sqlite3.Error` (db.py:494-498). Impact: search degrades to LIKE/empty results with no signal; corruption or write failures go undetected.

3. FTS sync is Python-side only. `delete_session` (db.py:734-738), `delete_source` (db.py:874-878), `delete_chunk` (db.py:1063-1069), and `update_chunk` (db.py:1056-1059) manually keep the standalone `chunks_fts` table (db.py:250-256) in sync; no triggers exist, so any raw SQL chunk delete orphans FTS rows.

Fixes verified in current code:
- Chunk items can no longer carry `source_id`; `create_chunks` rejects unknown fields (db.py:989-991) â€” resolves improve.md P0 chunk duplication.
- All write paths run inside `with conn:` transactions (db.py:652, 806, 951, 995, 1197, 1214, 1405, 1535); `busy_timeout=5000` and WAL for file DBs (db.py:574-579).
- `chunks_fts` is standalone keyed by `chunk_id`, so FK cascade deletes cannot resurrect stale hits (db.py:250-256).

Top two next actions:
1. Add schema versioning/migrations. Acceptance: `PRAGMA user_version` read at open; ordered migrations apply `ALTER TABLE` for older versions; an existing `.db` opens without data loss.
2. Harden and test FTS cleanup (triggers or full helper coverage). Acceptance: API chunk delete/update keeps `chunks_fts` row count equal to `chunks`; regression tests cover chunkâ†’DB round trip, FTS cleanup, and malformed model JSON (improve.md track #3).