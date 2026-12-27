"""SQLite storage layer for Smashpaper (architecture: ``server/db.py``).

Self-contained, standard library only.  Tables: ``sessions``, ``sources``,
``chunks``, ``lessons``, ``beats`` and ``messages`` (plus a ``chunks_fts``
FTS5 index over chunk text for keyword search, per the build plan).

No credentials are stored here: there are no API-key columns and this module
never reads provider keys from the environment.  Keep secrets in server
configuration (``.env``), never in the database.

All SQL values are bound parameters.  The only non-parameterised SQL text is
identifiers taken from internal whitelists (table/column names in UPDATE
statements) -- caller-supplied field names are validated against those
whitelists and rejected if unknown.

Two equivalent entry points:

* :class:`Database` -- holds one connection (thread-safe via a lock) and is
  the recommended API for the server::

      db = Database("data/smashpaper.db")          # or Database(":memory:")
      s = db.create_session(topic="Voltage", minutes=15, language="hi-IN")
      src = db.create_source(s["id"], title="Notes", kind="file")
      ch = db.create_chunk(s["id"], src["id"], "A battery pushes charge ...", page_number=1)
      hits = db.search_chunks(s["id"], "battery voltage")
      les = db.create_lesson(s["id"], title="Circuits", minutes=10,
                             goals=["Explain voltage"], source_chunk_ids=[ch["id"]])
      beat = db.create_beat(s["id"], les["id"], beat_id="l1-b3",
                            say="A battery pushes charge around the loop.",
                            board=[{"do": "add", "id": "bat", "type": "battery", "slot": "left"}])
      db.add_message(s["id"], role="tutor", content="Voltage is the push.", turn_id="t1")
      db.close()

* Module-level functions taking a ``sqlite3.Connection`` first, for callers
  that manage their own connection (see :func:`connect`).  They create the
  schema on first use, so a fresh connection works without an init call.

Returned rows are plain ``dict`` objects.  ``*_json`` columns are decoded to
Python values under clean names: ``metadata`` (dict), ``goals`` /
``source_chunk_ids`` / ``board`` (lists), ``quiz`` / ``ask`` (dict or None).

Invalid arguments raise ``ValueError``; duplicate ids/positions and other
constraint violations raise ``sqlite3.IntegrityError``.
"""

from __future__ import annotations

import json
import math
import logging
import re
import sqlite3
import threading
import uuid
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "DEFAULT_DB_PATH",
    "SESSION_STATES",
    "BEAT_STATUSES",
    "Database",
    "connect",
    "init_db",
    # sessions
    "create_session",
    "get_session",
    "list_sessions",
    "update_session",
    "set_session_state",
    "delete_session",
    # sources
    "create_source",
    "get_source",
    "list_sources",
    "update_source",
    "set_source_selected",
    "delete_source",
    # chunks
    "create_chunk",
    "add_chunk",
    "create_chunks",
    "add_chunks",
    "get_chunk",
    "list_chunks",
    "update_chunk",
    "delete_chunk",
    "search_chunks",
    # lessons
    "create_lesson",
    "create_lessons",
    "get_lesson",
    "list_lessons",
    "update_lesson",
    "reorder_lessons",
    "delete_lesson",
    # beats
    "create_beat",
    "create_beats",
    "get_beat",
    "list_beats",
    "update_beat",
    "set_beat_status",
    "delete_beat",
    # messages
    "add_message",
    "create_message",
    "get_message",
    "list_messages",
]

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "smashpaper.db"

# Session lifecycle: setup -> research -> syllabus -> classroom states
# (TEACHING / LISTENING / ANSWERING / RESUMING / WAITING from the build plan,
# stored lower-case), plus paused/ended.
SESSION_STATES = frozenset(
    {
        "setup",
        "research",
        "syllabus",
        "classroom",
        "teaching",
        "listening",
        "answering",
        "resuming",
        "waiting",
        "paused",
        "ended",
    }
)

# Beat queue lifecycle: generating -> voicing -> ready -> playing -> done,
# with interrupted beats kept for replay/resume.
BEAT_STATUSES = frozenset(
    {"pending", "generating", "voicing", "ready", "playing", "done", "interrupted", "skipped", "error"}
)

_SCHEMA_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        topic TEXT NOT NULL,
        source_mode TEXT NOT NULL DEFAULT '',
        level TEXT NOT NULL DEFAULT '',
        language TEXT NOT NULL DEFAULT '',
        goal TEXT NOT NULL DEFAULT '',
        minutes INTEGER NOT NULL DEFAULT 0 CHECK (minutes >= 0),
        state TEXT NOT NULL DEFAULT 'setup',
        current_lesson_id TEXT,
        current_beat_id TEXT,
        turn_id TEXT NOT NULL DEFAULT '',
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sources (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        kind TEXT NOT NULL DEFAULT 'file',
        title TEXT NOT NULL,
        url TEXT NOT NULL DEFAULT '',
        file_name TEXT NOT NULL DEFAULT '',
        content TEXT NOT NULL DEFAULT '',
        summary TEXT NOT NULL DEFAULT '',
        score REAL,
        selected INTEGER NOT NULL DEFAULT 1 CHECK (selected IN (0, 1)),
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        page_number INTEGER CHECK (page_number IS NULL OR page_number >= 0),
        text TEXT NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE (source_id, position)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS lessons (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        title TEXT NOT NULL,
        description TEXT NOT NULL DEFAULT '',
        minutes INTEGER NOT NULL CHECK (minutes >= 1),
        goals_json TEXT NOT NULL DEFAULT '[]',
        source_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
        quiz_json TEXT,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE (session_id, position)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS beats (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        lesson_id TEXT NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK (position >= 0),
        heading TEXT NOT NULL DEFAULT '',
        say TEXT NOT NULL DEFAULT '',
        picture TEXT NOT NULL DEFAULT '',
        board_json TEXT NOT NULL DEFAULT '[]',
        ask_json TEXT,
        status TEXT NOT NULL DEFAULT 'pending',
        audio_path TEXT NOT NULL DEFAULT '',
        duration_seconds REAL CHECK (duration_seconds IS NULL OR duration_seconds >= 0),
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE (lesson_id, position)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        lesson_id TEXT REFERENCES lessons(id) ON DELETE SET NULL,
        beat_id TEXT REFERENCES beats(id) ON DELETE SET NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        turn_id TEXT NOT NULL DEFAULT '',
        replying_to_teacher INTEGER NOT NULL DEFAULT 0 CHECK (replying_to_teacher IN (0, 1)),
        metadata_json TEXT NOT NULL DEFAULT '{}',
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_sources_session ON sources (session_id)",
    "CREATE INDEX IF NOT EXISTS idx_chunks_session ON chunks (session_id)",
    "CREATE INDEX IF NOT EXISTS idx_chunks_source_position ON chunks (source_id, position)",
    "CREATE INDEX IF NOT EXISTS idx_lessons_session_position ON lessons (session_id, position)",
    "CREATE INDEX IF NOT EXISTS idx_beats_lesson_position ON beats (lesson_id, position)",
    "CREATE INDEX IF NOT EXISTS idx_beats_session_status ON beats (session_id, status)",
    "CREATE INDEX IF NOT EXISTS idx_messages_session_created ON messages (session_id, created_at)",
]

# Standalone (not external-content) FTS5 table keyed by chunk id, so search
# joins back to ``chunks`` and can never return rows for deleted chunks even
# if a cascade delete bypasses the Python-level FTS cleanup.
_FTS_STATEMENT = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts "
    "USING fts5(chunk_id UNINDEXED, text, tokenize='porter unicode61')"
)

# column -> (public name, factory for NULL/missing)
_SESSION_JSON = {"metadata_json": ("metadata", dict)}
_SOURCE_JSON = {"metadata_json": ("metadata", dict)}
_CHUNK_JSON = {"metadata_json": ("metadata", dict)}
_LESSON_JSON = {
    "goals_json": ("goals", list),
    "source_chunk_ids_json": ("source_chunk_ids", list),
    "quiz_json": ("quiz", lambda: None),
    "metadata_json": ("metadata", dict),
}
_BEAT_JSON = {
    "board_json": ("board", list),
    "ask_json": ("ask", lambda: None),
    "metadata_json": ("metadata", dict),
}
_MESSAGE_JSON = {"metadata_json": ("metadata", dict)}


# --------------------------------------------------------------------------
# small validators / helpers
# --------------------------------------------------------------------------


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_id(value: Any, field: str = "id") -> str:
    if value is None:
        return uuid.uuid4().hex
    return _str_field(value, field, required=True, max_len=200)


def _str_field(
    value: Any,
    field: str,
    *,
    required: bool = False,
    strip: bool = True,
    max_len: int | None = None,
) -> str:
    if value is None:
        if required:
            raise ValueError(f"{field} is required")
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    if strip:
        value = value.strip()
    if required and not value.strip():
        raise ValueError(f"{field} must not be empty")
    if max_len is not None and len(value) > max_len:
        raise ValueError(f"{field} must be at most {max_len} characters")
    return value


def _lower_str_field(value: Any, field: str, *, required: bool = False, max_len: int = 50) -> str:
    return _str_field(value, field, required=required, max_len=max_len).lower()


def _optional_id(value: Any, field: str) -> str | None:
    if value is None:
        return None
    return _str_field(value, field, required=True, max_len=200)


def _int_field(value: Any, field: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be an integer")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{field} must be an integer")
        value = int(value)
    if not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{field} must be at least {minimum}")
    return value


def _bool_field(value: Any, field: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and value in (0, 1):
        return value
    raise ValueError(f"{field} must be a boolean")


def _score_field(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("score must be a number or None")
    score = float(value)
    if not math.isfinite(score):
        raise ValueError("score must be finite")
    return score


def _duration_field(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("duration_seconds must be a number or None")
    duration = float(value)
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("duration_seconds must be a finite number >= 0")
    return duration


def _state_field(value: Any) -> str:
    state = _lower_str_field(value, "state", required=True, max_len=50)
    if state not in SESSION_STATES:
        raise ValueError(f"state must be one of {sorted(SESSION_STATES)}")
    return state


def _status_field(value: Any) -> str:
    status = _lower_str_field(value, "status", required=True, max_len=50)
    if status not in BEAT_STATUSES:
        raise ValueError(f"status must be one of {sorted(BEAT_STATUSES)}")
    return status


def _dumps(value: Any, field: str) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be JSON-serializable") from exc


def _metadata_json(value: Any) -> str:
    if value is None:
        return "{}"
    if not isinstance(value, Mapping):
        raise ValueError("metadata must be a dict or None")
    return _dumps(dict(value), "metadata")


def _str_list_json(value: Any, field: str) -> str:
    if value is None:
        return "[]"
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise ValueError(f"{field} must be a list of strings")
    items = [_str_field(item, field) for item in value]
    return _dumps(items, field)


def _dict_json(value: Any, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a dict or None")
    return _dumps(dict(value), field)


def _board_json(value: Any) -> str:
    if value is None:
        return "[]"
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise ValueError("board must be a list of dicts")
    items = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ValueError("board must be a list of dicts")
        items.append(dict(item))
    return _dumps(items, "board")


def _limit_offset(limit: Any, offset: Any, *, max_limit: int) -> tuple[int, int]:
    limit = _int_field(limit, "limit", minimum=1)
    if limit > max_limit:
        raise ValueError(f"limit must be at most {max_limit}")
    offset = _int_field(offset, "offset", minimum=0)
    return limit, offset


def _decode(row: sqlite3.Row | None, mapping: dict[str, tuple[str, Any]]) -> dict[str, Any] | None:
    if row is None:
        return None
    out = dict(row)
    for column, (public, factory) in mapping.items():
        raw = out.pop(column, None)
        if raw is None:
            out[public] = factory()
            continue
        try:
            out[public] = json.loads(raw)
        except (TypeError, ValueError):
            out[public] = raw
    return out


def _session_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return _decode(row, _SESSION_JSON)


def _source_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return _decode(row, _SOURCE_JSON)


def _chunk_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return _decode(row, _CHUNK_JSON)


def _lesson_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return _decode(row, _LESSON_JSON)


def _beat_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return _decode(row, _BEAT_JSON)


def _message_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return _decode(row, _MESSAGE_JSON)


_SCHEMA_NAMES = {
    statement.split("IF NOT EXISTS", 1)[1].split()[0] for statement in _SCHEMA_STATEMENTS
} | {"chunks_fts"}


def _ensure_schema(conn: sqlite3.Connection) -> None:
    if conn.row_factory is None:
        conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    # Skip only when every table and index is present, so that databases made
    # by older versions get whatever they are missing.
    present = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
    if _SCHEMA_NAMES <= present:
        return
    for statement in _SCHEMA_STATEMENTS:
        conn.execute(statement)
    try:
        conn.execute(_FTS_STATEMENT)
    except sqlite3.Error:
        # No FTS5 in this SQLite build: tables still work, search falls back to LIKE.
        pass


def _fts_execute(conn: sqlite3.Connection, sql: str, params: tuple[Any, ...]) -> None:
    try:
        conn.execute(sql, params)
    except sqlite3.Error as exc:
        logging.getLogger(__name__).warning("chunks_fts update failed: %s", exc)


def _fts_available(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        ("chunks_fts",),
    ).fetchone()
    return row is not None


def _require_session(conn: sqlite3.Connection, session_id: str) -> None:
    if _fetch_session(conn, session_id) is None:
        raise ValueError(f"unknown session_id: {session_id!r}")


def _build_set(
    fields: dict[str, Any],
    spec: dict[str, tuple[str, Any]],
    entity: str,
) -> tuple[str, list[Any]]:
    """Build ``col = ?, ...`` from an internal whitelist; values stay bound."""
    if not fields:
        raise ValueError("at least one field to update is required")
    unknown = sorted(set(fields) - set(spec))
    if unknown:
        raise ValueError(f"unknown {entity} field(s): {unknown}; allowed: {sorted(spec)}")
    parts: list[str] = []
    params: list[Any] = []
    for name, value in fields.items():
        column, converter = spec[name]
        parts.append(f"{column} = ?")
        params.append(converter(value))
    return ", ".join(parts), params


def _bulk_items(items: Any, allowed: set[str], entity: str) -> list[dict[str, Any]]:
    if items is None or isinstance(items, (str, bytes, Mapping)) or not isinstance(items, Iterable):
        raise ValueError(f"{entity} items must be a list of dicts")
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError(f"each {entity} item must be a dict")
        unknown = sorted(set(item) - allowed)
        if unknown:
            raise ValueError(f"unknown {entity} field(s): {unknown}; allowed: {sorted(allowed)}")
        out.append(dict(item))
    return out


# --------------------------------------------------------------------------
# connection / schema
# --------------------------------------------------------------------------


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with the Smashpaper schema ready to use.

    ``path`` may be ``None`` (default :data:`DEFAULT_DB_PATH`), ``":memory:"``,
    or a file path (parent directories are created).  The returned connection
    has ``Row`` results, foreign keys on, WAL for file databases, and the
    schema created if missing.  Caller is responsible for closing it.
    """
    if path is None:
        target: str | Path = DEFAULT_DB_PATH
    else:
        target = path
    if isinstance(target, str) and target == ":memory:":
        conn = sqlite3.connect(":memory:", check_same_thread=False)
    else:
        db_path = Path(target).expanduser()
        if str(db_path.parent):
            db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    if not (isinstance(target, str) and target == ":memory:"):
        try:
            conn.execute("PRAGMA journal_mode = WAL")
        except sqlite3.Error:
            pass
    _ensure_schema(conn)
    conn.commit()
    return conn


def init_db(path: str | Path | None = None) -> "Database":
    """Create/open the database at ``path`` (schema ensured); return a :class:`Database`."""
    return Database(path)


# --------------------------------------------------------------------------
# sessions
# --------------------------------------------------------------------------


def _fetch_session(conn: sqlite3.Connection, session_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return _session_dict(row)


def _insert_session(
    conn: sqlite3.Connection,
    *,
    topic: Any,
    source_mode: Any = "",
    level: Any = "",
    language: Any = "",
    goal: Any = "",
    minutes: Any = 0,
    state: Any = "setup",
    current_lesson_id: Any = None,
    current_beat_id: Any = None,
    turn_id: Any = "",
    metadata: Any = None,
    session_id: Any = None,
) -> dict[str, Any]:
    now = _now()
    sid = _new_id(session_id, "session_id")
    conn.execute(
        """
        INSERT INTO sessions
            (id, topic, source_mode, level, language, goal, minutes, state,
             current_lesson_id, current_beat_id, turn_id, metadata_json,
             created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            sid,
            _str_field(topic, "topic", required=True, max_len=1000),
            _str_field(source_mode, "source_mode", max_len=100),
            _str_field(level, "level", max_len=100),
            _str_field(language, "language", max_len=100),
            _str_field(goal, "goal", max_len=1000),
            _int_field(minutes, "minutes", minimum=0),
            _state_field(state),
            _optional_id(current_lesson_id, "current_lesson_id"),
            _optional_id(current_beat_id, "current_beat_id"),
            _str_field(turn_id, "turn_id", max_len=200),
            _metadata_json(metadata),
            now,
            now,
        ),
    )
    return _fetch_session(conn, sid)  # type: ignore[return-value]


def create_session(conn: sqlite3.Connection, **kwargs: Any) -> dict[str, Any]:
    """Create a session.  Keyword args: ``topic`` (required), ``source_mode``,
    ``level``, ``language``, ``goal``, ``minutes`` (total planned, >= 0),
    ``state``, ``current_lesson_id``, ``current_beat_id``, ``turn_id``,
    ``metadata``, ``session_id``.  Returns the session dict."""
    _ensure_schema(conn)
    with conn:
        return _insert_session(conn, **kwargs)


def get_session(conn: sqlite3.Connection, session_id: Any) -> dict[str, Any] | None:
    """Return one session dict by id, or ``None``."""
    _ensure_schema(conn)
    return _fetch_session(conn, _str_field(session_id, "session_id", required=True, max_len=200))


def list_sessions(
    conn: sqlite3.Connection, *, limit: Any = 100, offset: Any = 0
) -> list[dict[str, Any]]:
    """List sessions, newest first."""
    _ensure_schema(conn)
    limit, offset = _limit_offset(limit, offset, max_limit=1000)
    rows = conn.execute(
        "SELECT * FROM sessions ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
        (limit, offset),
    ).fetchall()
    return [_session_dict(r) for r in rows]  # type: ignore[misc]


_SESSION_SPEC: dict[str, tuple[str, Any]] = {
    "topic": ("topic", lambda v: _str_field(v, "topic", required=True, max_len=1000)),
    "source_mode": ("source_mode", lambda v: _str_field(v, "source_mode", max_len=100)),
    "level": ("level", lambda v: _str_field(v, "level", max_len=100)),
    "language": ("language", lambda v: _str_field(v, "language", max_len=100)),
    "goal": ("goal", lambda v: _str_field(v, "goal", max_len=1000)),
    "minutes": ("minutes", lambda v: _int_field(v, "minutes", minimum=0)),
    "state": ("state", _state_field),
    "current_lesson_id": ("current_lesson_id", lambda v: _optional_id(v, "current_lesson_id")),
    "current_beat_id": ("current_beat_id", lambda v: _optional_id(v, "current_beat_id")),
    "turn_id": ("turn_id", lambda v: _str_field(v, "turn_id", max_len=200)),
    "metadata": ("metadata_json", _metadata_json),
}


def update_session(conn: sqlite3.Connection, session_id: Any, **fields: Any) -> dict[str, Any] | None:
    """Update whitelisted session fields; returns the session or ``None``."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    clause, params = _build_set(fields, _SESSION_SPEC, "session")
    with conn:
        if _fetch_session(conn, sid) is None:
            return None
        conn.execute(
            f"UPDATE sessions SET {clause}, updated_at = ? WHERE id = ?",  # noqa: S608 - internal whitelist
            (*params, _now(), sid),
        )
        return _fetch_session(conn, sid)


def set_session_state(
    conn: sqlite3.Connection,
    session_id: Any,
    state: Any,
    *,
    turn_id: Any = None,
    current_lesson_id: Any = None,
    current_beat_id: Any = None,
) -> dict[str, Any] | None:
    """Move a session to a new lifecycle state (see :data:`SESSION_STATES`).

    ``turn_id`` / ``current_lesson_id`` / ``current_beat_id`` are only changed
    when not ``None``; use :func:`update_session` to clear them.  Returns the
    session dict or ``None`` if it does not exist."""
    fields: dict[str, Any] = {"state": state}
    if turn_id is not None:
        fields["turn_id"] = turn_id
    if current_lesson_id is not None:
        fields["current_lesson_id"] = current_lesson_id
    if current_beat_id is not None:
        fields["current_beat_id"] = current_beat_id
    return update_session(conn, session_id, **fields)


def delete_session(conn: sqlite3.Connection, session_id: Any) -> bool:
    """Delete a session (cascades to sources/chunks/lessons/beats/messages)."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    with conn:
        _fts_execute(
            conn,
            "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT id FROM chunks WHERE session_id = ?)",
            (sid,),
        )
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))
        return cur.rowcount > 0


# --------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------


def _fetch_source(conn: sqlite3.Connection, source_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    return _source_dict(row)


def _insert_source(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    title: Any,
    kind: Any = "file",
    url: Any = "",
    file_name: Any = "",
    content: Any = "",
    summary: Any = "",
    score: Any = None,
    selected: Any = True,
    metadata: Any = None,
    source_id: Any = None,
) -> dict[str, Any]:
    _require_session(conn, session_id)
    now = _now()
    sid = _new_id(source_id, "source_id")
    conn.execute(
        """
        INSERT INTO sources
            (id, session_id, kind, title, url, file_name, content, summary,
             score, selected, metadata_json, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            sid,
            session_id,
            _lower_str_field(kind, "kind", required=True),
            _str_field(title, "title", required=True, max_len=1000),
            _str_field(url, "url", max_len=5000),
            _str_field(file_name, "file_name", max_len=1000),
            _str_field(content, "content", strip=False),
            _str_field(summary, "summary", strip=False),
            _score_field(score),
            _bool_field(selected, "selected"),
            _metadata_json(metadata),
            now,
            now,
        ),
    )
    return _fetch_source(conn, sid)  # type: ignore[return-value]


def create_source(conn: sqlite3.Connection, session_id: Any, **kwargs: Any) -> dict[str, Any]:
    """Create a source (uploaded ``file`` or web ``kind``) for a session.

    Keyword args: ``title`` (required), ``kind``, ``url``, ``file_name``,
    ``content`` (prefer storing large text in chunks), ``summary``,
    ``score`` (relevance vs. the brief, number or None), ``selected``
    (learner ticked it for the planner), ``metadata``, ``source_id``."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    with conn:
        return _insert_source(conn, sid, **kwargs)


def get_source(conn: sqlite3.Connection, source_id: Any) -> dict[str, Any] | None:
    _ensure_schema(conn)
    return _fetch_source(conn, _str_field(source_id, "source_id", required=True, max_len=200))


def list_sources(
    conn: sqlite3.Connection,
    session_id: Any,
    *,
    selected_only: Any = False,
    limit: Any = 500,
    offset: Any = 0,
) -> list[dict[str, Any]]:
    """List a session's sources in creation order."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    limit, offset = _limit_offset(limit, offset, max_limit=10000)
    sql = "SELECT * FROM sources WHERE session_id = ?"
    params: list[Any] = [sid]
    if _bool_field(selected_only, "selected_only"):
        sql += " AND selected = 1"
    sql += " ORDER BY created_at ASC, rowid ASC LIMIT ? OFFSET ?"
    params += [limit, offset]
    rows = conn.execute(sql, params).fetchall()
    return [_source_dict(r) for r in rows]  # type: ignore[misc]


_SOURCE_SPEC: dict[str, tuple[str, Any]] = {
    "title": ("title", lambda v: _str_field(v, "title", required=True, max_len=1000)),
    "kind": ("kind", lambda v: _lower_str_field(v, "kind", required=True)),
    "url": ("url", lambda v: _str_field(v, "url", max_len=5000)),
    "file_name": ("file_name", lambda v: _str_field(v, "file_name", max_len=1000)),
    "content": ("content", lambda v: _str_field(v, "content", strip=False)),
    "summary": ("summary", lambda v: _str_field(v, "summary", strip=False)),
    "score": ("score", _score_field),
    "selected": ("selected", lambda v: _bool_field(v, "selected")),
    "metadata": ("metadata_json", _metadata_json),
}


def update_source(conn: sqlite3.Connection, source_id: Any, **fields: Any) -> dict[str, Any] | None:
    _ensure_schema(conn)
    sid = _str_field(source_id, "source_id", required=True, max_len=200)
    clause, params = _build_set(fields, _SOURCE_SPEC, "source")
    with conn:
        if _fetch_source(conn, sid) is None:
            return None
        conn.execute(
            f"UPDATE sources SET {clause}, updated_at = ? WHERE id = ?",  # noqa: S608 - internal whitelist
            (*params, _now(), sid),
        )
        return _fetch_source(conn, sid)


def set_source_selected(conn: sqlite3.Connection, source_id: Any, selected: Any) -> dict[str, Any] | None:
    """Tick/untick a source for the planner.  Returns the source or ``None``."""
    return update_source(conn, source_id, selected=selected)


def delete_source(conn: sqlite3.Connection, source_id: Any) -> bool:
    """Delete a source (cascades to its chunks)."""
    _ensure_schema(conn)
    sid = _str_field(source_id, "source_id", required=True, max_len=200)
    with conn:
        _fts_execute(
            conn,
            "DELETE FROM chunks_fts WHERE chunk_id IN (SELECT id FROM chunks WHERE source_id = ?)",
            (sid,),
        )
        cur = conn.execute("DELETE FROM sources WHERE id = ?", (sid,))
        return cur.rowcount > 0


# --------------------------------------------------------------------------
# chunks
# --------------------------------------------------------------------------


def _fetch_chunk(conn: sqlite3.Connection, chunk_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
    return _chunk_dict(row)


def _insert_chunk(
    conn: sqlite3.Connection,
    session_id: str,
    source_id: str,
    text: Any,
    *,
    page_number: Any = None,
    position: Any = None,
    metadata: Any = None,
    chunk_id: Any = None,
) -> dict[str, Any]:
    source = _fetch_source(conn, source_id)
    if source is None:
        raise ValueError(f"unknown source_id: {source_id!r}")
    if source["session_id"] != session_id:
        raise ValueError("source_id does not belong to session_id")
    clean_text = _str_field(text, "text", required=True, strip=False)
    if position is None:
        row = conn.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 AS nxt FROM chunks WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        pos = int(row["nxt"])
    else:
        pos = _int_field(position, "position", minimum=0)
    page = None if page_number is None else _int_field(page_number, "page_number", minimum=0)
    now = _now()
    cid = _new_id(chunk_id, "chunk_id")
    conn.execute(
        """
        INSERT INTO chunks
            (id, session_id, source_id, position, page_number, text,
             metadata_json, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (cid, session_id, source_id, pos, page, clean_text, _metadata_json(metadata), now, now),
    )
    _fts_execute(conn, "INSERT INTO chunks_fts (chunk_id, text) VALUES (?, ?)", (cid, clean_text))
    return _fetch_chunk(conn, cid)  # type: ignore[return-value]


def create_chunk(
    conn: sqlite3.Connection,
    session_id: Any,
    source_id: Any,
    text: Any,
    *,
    page_number: Any = None,
    position: Any = None,
    metadata: Any = None,
    chunk_id: Any = None,
) -> dict[str, Any]:
    """Add one text chunk of a source, keeping its page/slide number.

    ``position`` defaults to the next index within the source."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    src = _str_field(source_id, "source_id", required=True, max_len=200)
    with conn:
        return _insert_chunk(conn, sid, src, text, page_number=page_number, position=position,
                               metadata=metadata, chunk_id=chunk_id)


add_chunk = create_chunk

_CHUNK_ITEM_FIELDS = {"text", "page_number", "position", "metadata", "chunk_id", "id"}


def _chunk_item_kwargs(item: dict[str, Any]) -> dict[str, Any]:
    if "text" not in item:
        raise ValueError("each chunk item requires 'text'")
    return {
        "page_number": item.get("page_number"),
        "position": item.get("position"),
        "metadata": item.get("metadata"),
        "chunk_id": item.get("chunk_id", item.get("id")),
    }


def create_chunks(
    conn: sqlite3.Connection, session_id: Any, source_id: Any, chunks: Any
) -> list[dict[str, Any]]:
    """Bulk-create chunks atomically.  Each item is a non-blank string or a
    dict with ``text`` plus optional ``page_number``/``position``/``metadata``/
    ``chunk_id`` (``id`` accepted as an alias for ``chunk_id``)."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    src = _str_field(source_id, "source_id", required=True, max_len=200)
    if isinstance(chunks, (str, bytes, Mapping)) or not isinstance(chunks, Iterable):
        raise ValueError("chunks must be a list of strings or dicts")
    materialised = list(chunks)
    items = []
    for chunk in materialised:
        if isinstance(chunk, str):
            items.append({"text": chunk})
        elif isinstance(chunk, Mapping):
            unknown = sorted(set(chunk) - _CHUNK_ITEM_FIELDS)
            if unknown:
                raise ValueError(f"unknown chunk field(s): {unknown}; allowed: {sorted(_CHUNK_ITEM_FIELDS)}")
            items.append(dict(chunk))
        else:
            raise ValueError("each chunk item must be a string or a dict")
    with conn:
        return [
            _insert_chunk(conn, sid, src, item["text"], **_chunk_item_kwargs(item))
            for item in items
        ]


add_chunks = create_chunks


def get_chunk(conn: sqlite3.Connection, chunk_id: Any) -> dict[str, Any] | None:
    _ensure_schema(conn)
    return _fetch_chunk(conn, _str_field(chunk_id, "chunk_id", required=True, max_len=200))


def list_chunks(
    conn: sqlite3.Connection,
    session_id: Any,
    *,
    source_id: Any = None,
    limit: Any = 1000,
    offset: Any = 0,
) -> list[dict[str, Any]]:
    """List a session's chunks ordered by position (then insertion order)."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    limit, offset = _limit_offset(limit, offset, max_limit=10000)
    sql = "SELECT * FROM chunks WHERE session_id = ?"
    params: list[Any] = [sid]
    if source_id is not None:
        sql += " AND source_id = ?"
        params.append(_str_field(source_id, "source_id", required=True, max_len=200))
    sql += " ORDER BY position ASC, created_at ASC, rowid ASC LIMIT ? OFFSET ?"
    params += [limit, offset]
    rows = conn.execute(sql, params).fetchall()
    return [_chunk_dict(r) for r in rows]  # type: ignore[misc]


_CHUNK_SPEC: dict[str, tuple[str, Any]] = {
    "text": ("text", lambda v: _str_field(v, "text", required=True, strip=False)),
    "page_number": (
        "page_number",
        lambda v: None if v is None else _int_field(v, "page_number", minimum=0),
    ),
    "position": ("position", lambda v: _int_field(v, "position", minimum=0)),
    "metadata": ("metadata_json", _metadata_json),
}


def update_chunk(conn: sqlite3.Connection, chunk_id: Any, **fields: Any) -> dict[str, Any] | None:
    """Update a chunk's text/page/metadata; FTS stays in sync."""
    _ensure_schema(conn)
    cid = _str_field(chunk_id, "chunk_id", required=True, max_len=200)
    clause, params = _build_set(fields, _CHUNK_SPEC, "chunk")
    with conn:
        if _fetch_chunk(conn, cid) is None:
            return None
        conn.execute(
            f"UPDATE chunks SET {clause}, updated_at = ? WHERE id = ?",  # noqa: S608 - internal whitelist
            (*params, _now(), cid),
        )
        if "text" in fields:
            clean = _CHUNK_SPEC["text"][1](fields["text"])
            _fts_execute(conn, "DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            _fts_execute(conn, "INSERT INTO chunks_fts (chunk_id, text) VALUES (?, ?)", (cid, clean))
        return _fetch_chunk(conn, cid)


def delete_chunk(conn: sqlite3.Connection, chunk_id: Any) -> bool:
    _ensure_schema(conn)
    cid = _str_field(chunk_id, "chunk_id", required=True, max_len=200)
    with conn:
        _fts_execute(conn, "DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
        cur = conn.execute("DELETE FROM chunks WHERE id = ?", (cid,))
        return cur.rowcount > 0


def search_chunks(
    conn: sqlite3.Connection, session_id: Any, query: Any, *, limit: Any = 20
) -> list[dict[str, Any]]:
    """Keyword-search a session's chunks (FTS5 ``porter unicode61``).

    Terms are matched with OR and ranked (best first).  The query is split
    into word terms and each term is quoted, so caller text is never
    interpreted as FTS/SQL syntax.  Without FTS5 this falls back to bound
    ``LIKE`` patterns.  FTS hits carry an extra ``rank`` key (lower is better)."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    if query is None:
        query = ""
    if not isinstance(query, str):
        raise ValueError("query must be a string")
    limit, _ = _limit_offset(limit, 0, max_limit=100)
    terms = re.findall(r"\w+", query, flags=re.UNICODE)
    if not terms:
        return []
    if _fts_available(conn):
        try:
            match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
            rows = conn.execute(
                """
                SELECT c.*, bm25(chunks_fts) AS rank
                FROM chunks_fts
                JOIN chunks AS c ON c.id = chunks_fts.chunk_id
                WHERE chunks_fts MATCH ? AND c.session_id = ?
                ORDER BY rank ASC, c.position ASC, c.rowid ASC
                LIMIT ?
                """,
                (match, sid, limit),
            ).fetchall()
            results: list[dict[str, Any]] = []
            for row in rows:
                item = _chunk_dict(row)
                assert item is not None
                item["rank"] = float(item["rank"]) if item.get("rank") is not None else None
                results.append(item)
            return results
        except sqlite3.Error:
            pass  # fall through to the LIKE search below
    clauses = ["c.session_id = ?"]
    params: list[Any] = [sid]
    for term in terms:
        escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        clauses.append("c.text LIKE ? ESCAPE '\\'")
        params.append(f"%{escaped}%")
    sql = (
        "SELECT c.* FROM chunks AS c WHERE c.session_id = ? AND ("
        + " OR ".join(clauses[1:])
        + ") ORDER BY c.position ASC, c.rowid ASC LIMIT ?"
    )
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [_chunk_dict(r) for r in rows]  # type: ignore[misc]


# --------------------------------------------------------------------------
# lessons
# --------------------------------------------------------------------------


def _fetch_lesson(conn: sqlite3.Connection, lesson_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM lessons WHERE id = ?", (lesson_id,)).fetchone()
    return _lesson_dict(row)


def _insert_lesson(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    title: Any,
    description: Any = "",
    minutes: Any = 1,
    goals: Any = None,
    source_chunk_ids: Any = None,
    quiz: Any = None,
    metadata: Any = None,
    position: Any = None,
    lesson_id: Any = None,
) -> dict[str, Any]:
    _require_session(conn, session_id)
    if position is None:
        row = conn.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 AS nxt FROM lessons WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        pos = int(row["nxt"])
    else:
        pos = _int_field(position, "position", minimum=0)
    now = _now()
    lid = _new_id(lesson_id, "lesson_id")
    conn.execute(
        """
        INSERT INTO lessons
            (id, session_id, position, title, description, minutes, goals_json,
             source_chunk_ids_json, quiz_json, metadata_json, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            lid,
            session_id,
            pos,
            _str_field(title, "title", required=True, max_len=1000),
            _str_field(description, "description", strip=False),
            _int_field(minutes, "minutes", minimum=1),
            _str_list_json(goals, "goals"),
            _str_list_json(source_chunk_ids, "source_chunk_ids"),
            _dict_json(quiz, "quiz"),
            _metadata_json(metadata),
            now,
            now,
        ),
    )
    return _fetch_lesson(conn, lid)  # type: ignore[return-value]


def create_lesson(conn: sqlite3.Connection, session_id: Any, **kwargs: Any) -> dict[str, Any]:
    """Create a lesson.  Keyword args: ``title`` (required), ``description``,
    ``minutes`` (>= 1), ``goals`` (list of strings), ``source_chunk_ids``
    (list of strings), ``quiz`` (dict or None), ``metadata``, ``position``,
    ``lesson_id``."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    with conn:
        return _insert_lesson(conn, sid, **kwargs)


_LESSON_ITEM_FIELDS = {
    "title", "description", "minutes", "goals", "source_chunk_ids",
    "quiz", "metadata", "position", "lesson_id", "id",
}


def create_lessons(
    conn: sqlite3.Connection, session_id: Any, lessons: Any
) -> list[dict[str, Any]]:
    """Bulk-create lessons atomically from dicts like :func:`create_lesson`."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    items = _bulk_items(lessons, _LESSON_ITEM_FIELDS, "lesson")
    with conn:
        results = []
        for item in items:
            item.setdefault("lesson_id", item.pop("id", None))
            results.append(_insert_lesson(conn, sid, **item))
        return results


def get_lesson(conn: sqlite3.Connection, lesson_id: Any) -> dict[str, Any] | None:
    _ensure_schema(conn)
    return _fetch_lesson(conn, _str_field(lesson_id, "lesson_id", required=True, max_len=200))


def list_lessons(
    conn: sqlite3.Connection, session_id: Any, *, limit: Any = 500, offset: Any = 0
) -> list[dict[str, Any]]:
    """List a session's lessons ordered by position."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    limit, offset = _limit_offset(limit, offset, max_limit=10000)
    rows = conn.execute(
        """
        SELECT * FROM lessons WHERE session_id = ?
        ORDER BY position ASC, created_at ASC, rowid ASC LIMIT ? OFFSET ?
        """,
        (sid, limit, offset),
    ).fetchall()
    return [_lesson_dict(r) for r in rows]  # type: ignore[misc]


_LESSON_SPEC: dict[str, tuple[str, Any]] = {
    "title": ("title", lambda v: _str_field(v, "title", required=True, max_len=1000)),
    "description": ("description", lambda v: _str_field(v, "description", strip=False)),
    "minutes": ("minutes", lambda v: _int_field(v, "minutes", minimum=1)),
    "goals": ("goals_json", lambda v: _str_list_json(v, "goals")),
    "source_chunk_ids": ("source_chunk_ids_json", lambda v: _str_list_json(v, "source_chunk_ids")),
    "quiz": ("quiz_json", lambda v: _dict_json(v, "quiz")),
    "metadata": ("metadata_json", _metadata_json),
    "position": ("position", lambda v: _int_field(v, "position", minimum=0)),
}


def update_lesson(conn: sqlite3.Connection, lesson_id: Any, **fields: Any) -> dict[str, Any] | None:
    _ensure_schema(conn)
    lid = _str_field(lesson_id, "lesson_id", required=True, max_len=200)
    clause, params = _build_set(fields, _LESSON_SPEC, "lesson")
    with conn:
        if _fetch_lesson(conn, lid) is None:
            return None
        conn.execute(
            f"UPDATE lessons SET {clause}, updated_at = ? WHERE id = ?",  # noqa: S608 - internal whitelist
            (*params, _now(), lid),
        )
        return _fetch_lesson(conn, lid)


def reorder_lessons(
    conn: sqlite3.Connection, session_id: Any, lesson_ids: Any
) -> list[dict[str, Any]]:
    """Set lesson order to ``lesson_ids`` (must be exactly the session's
    lessons, as a permutation).  Returns lessons in the new order.  This is
    the storage half of syllabus ``move`` operations."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    if isinstance(lesson_ids, (str, bytes)) or not isinstance(lesson_ids, Iterable):
        raise ValueError("lesson_ids must be a list of lesson ids")
    ordered = [_str_field(v, "lesson_id", required=True, max_len=200) for v in lesson_ids]
    with conn:
        current = _fetch_all_lessons(conn, sid)
        if {les["id"] for les in current} != set(ordered) or len(ordered) != len(current):
            raise ValueError("lesson_ids must be a permutation of the session's lessons")
        offset = 1000000  # temporary range avoids UNIQUE collisions while reassigning
        for les in current:
            conn.execute(
                "UPDATE lessons SET position = ? WHERE id = ?",
                (les["position"] + offset, les["id"]),
            )
        for index, lid in enumerate(ordered):
            conn.execute(
                "UPDATE lessons SET position = ?, updated_at = ? WHERE id = ?",
                (index, _now(), lid),
            )
        return _fetch_all_lessons(conn, sid)


def _fetch_all_lessons(conn: sqlite3.Connection, session_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM lessons WHERE session_id = ? ORDER BY position ASC, rowid ASC",
        (session_id,),
    ).fetchall()
    return [_lesson_dict(r) for r in rows]  # type: ignore[misc]


def delete_lesson(conn: sqlite3.Connection, lesson_id: Any) -> bool:
    """Delete a lesson (cascades to its beats; messages keep their text)."""
    _ensure_schema(conn)
    lid = _str_field(lesson_id, "lesson_id", required=True, max_len=200)
    with conn:
        cur = conn.execute("DELETE FROM lessons WHERE id = ?", (lid,))
        return cur.rowcount > 0


# --------------------------------------------------------------------------
# beats
# --------------------------------------------------------------------------


def _fetch_beat(conn: sqlite3.Connection, beat_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM beats WHERE id = ?", (beat_id,)).fetchone()
    return _beat_dict(row)


def _resolve_ask(ask: Any, check: Any) -> str | None:
    if ask is not None and check is not None and ask != check:
        raise ValueError("pass only one of ask/check")
    return _dict_json(ask if ask is not None else check, "ask")


def _insert_beat(
    conn: sqlite3.Connection,
    session_id: str,
    lesson_id: str,
    *,
    say: Any = "",
    heading: Any = "",
    picture: Any = "",
    board: Any = None,
    ask: Any = None,
    check: Any = None,
    status: Any = "pending",
    audio_path: Any = "",
    duration_seconds: Any = None,
    metadata: Any = None,
    position: Any = None,
    beat_id: Any = None,
) -> dict[str, Any]:
    lesson = _fetch_lesson(conn, lesson_id)
    if lesson is None:
        raise ValueError(f"unknown lesson_id: {lesson_id!r}")
    if lesson["session_id"] != session_id:
        raise ValueError("lesson_id does not belong to session_id")
    if position is None:
        row = conn.execute(
            "SELECT COALESCE(MAX(position), -1) + 1 AS nxt FROM beats WHERE lesson_id = ?",
            (lesson_id,),
        ).fetchone()
        pos = int(row["nxt"])
    else:
        pos = _int_field(position, "position", minimum=0)
    now = _now()
    bid = _new_id(beat_id, "beat_id")
    conn.execute(
        """
        INSERT INTO beats
            (id, session_id, lesson_id, position, heading, say, picture,
             board_json, ask_json, status, audio_path, duration_seconds,
             metadata_json, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            bid,
            session_id,
            lesson_id,
            pos,
            _str_field(heading, "heading", max_len=1000),
            _str_field(say, "say", strip=False),
            _str_field(picture, "picture", strip=False),
            _board_json(board),
            _resolve_ask(ask, check),
            _status_field(status),
            _str_field(audio_path, "audio_path", max_len=2000),
            _duration_field(duration_seconds),
            _metadata_json(metadata),
            now,
            now,
        ),
    )
    return _fetch_beat(conn, bid)  # type: ignore[return-value]


def create_beat(
    conn: sqlite3.Connection, session_id: Any, lesson_id: Any, **kwargs: Any
) -> dict[str, Any]:
    """Create one beat of a lesson.  Keyword args: ``say`` (spoken text),
    ``heading``, ``picture``, ``board`` (list of board-action dicts),
    ``ask`` (teacher question/check dict or None; ``check`` is an accepted
    alias), ``status``, ``audio_path``, ``duration_seconds``, ``metadata``,
    ``position``, ``beat_id``."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    lid = _str_field(lesson_id, "lesson_id", required=True, max_len=200)
    with conn:
        return _insert_beat(conn, sid, lid, **kwargs)


_BEAT_ITEM_FIELDS = {
    "say", "heading", "picture", "board", "ask", "check", "status",
    "audio_path", "duration_seconds", "metadata", "position", "beat_id", "id",
}


def create_beats(
    conn: sqlite3.Connection, session_id: Any, lesson_id: Any, beats: Any
) -> list[dict[str, Any]]:
    """Bulk-create beats atomically from dicts like :func:`create_beat`."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    lid = _str_field(lesson_id, "lesson_id", required=True, max_len=200)
    items = _bulk_items(beats, _BEAT_ITEM_FIELDS, "beat")
    with conn:
        results = []
        for item in items:
            item.setdefault("beat_id", item.pop("id", None))
            results.append(_insert_beat(conn, sid, lid, **item))
        return results


def get_beat(conn: sqlite3.Connection, beat_id: Any) -> dict[str, Any] | None:
    _ensure_schema(conn)
    return _fetch_beat(conn, _str_field(beat_id, "beat_id", required=True, max_len=200))


def list_beats(
    conn: sqlite3.Connection,
    lesson_id: Any,
    *,
    status: Any = None,
    limit: Any = 1000,
    offset: Any = 0,
) -> list[dict[str, Any]]:
    """List a lesson's beats ordered by position, optionally one status."""
    _ensure_schema(conn)
    lid = _str_field(lesson_id, "lesson_id", required=True, max_len=200)
    limit, offset = _limit_offset(limit, offset, max_limit=10000)
    sql = "SELECT * FROM beats WHERE lesson_id = ?"
    params: list[Any] = [lid]
    if status is not None:
        sql += " AND status = ?"
        params.append(_status_field(status))
    sql += " ORDER BY position ASC, created_at ASC, rowid ASC LIMIT ? OFFSET ?"
    params += [limit, offset]
    rows = conn.execute(sql, params).fetchall()
    return [_beat_dict(r) for r in rows]  # type: ignore[misc]


_BEAT_SPEC: dict[str, tuple[str, Any]] = {
    "say": ("say", lambda v: _str_field(v, "say", strip=False)),
    "heading": ("heading", lambda v: _str_field(v, "heading", max_len=1000)),
    "picture": ("picture", lambda v: _str_field(v, "picture", strip=False)),
    "board": ("board_json", _board_json),
    "ask": ("ask_json", lambda v: _dict_json(v, "ask")),
    "check": ("ask_json", lambda v: _dict_json(v, "check")),
    "status": ("status", _status_field),
    "audio_path": ("audio_path", lambda v: _str_field(v, "audio_path", max_len=2000)),
    "duration_seconds": ("duration_seconds", _duration_field),
    "metadata": ("metadata_json", _metadata_json),
    "position": ("position", lambda v: _int_field(v, "position", minimum=0)),
}


def update_beat(conn: sqlite3.Connection, beat_id: Any, **fields: Any) -> dict[str, Any] | None:
    _ensure_schema(conn)
    bid = _str_field(beat_id, "beat_id", required=True, max_len=200)
    if "ask" in fields and "check" in fields and fields["ask"] != fields["check"]:
        raise ValueError("pass only one of ask/check")
    clause, params = _build_set(fields, _BEAT_SPEC, "beat")
    with conn:
        if _fetch_beat(conn, bid) is None:
            return None
        conn.execute(
            f"UPDATE beats SET {clause}, updated_at = ? WHERE id = ?",  # noqa: S608 - internal whitelist
            (*params, _now(), bid),
        )
        return _fetch_beat(conn, bid)


def set_beat_status(conn: sqlite3.Connection, beat_id: Any, status: Any) -> dict[str, Any] | None:
    """Advance a beat in the queue (see :data:`BEAT_STATUSES`)."""
    return update_beat(conn, beat_id, status=status)


def delete_beat(conn: sqlite3.Connection, beat_id: Any) -> bool:
    _ensure_schema(conn)
    bid = _str_field(beat_id, "beat_id", required=True, max_len=200)
    with conn:
        cur = conn.execute("DELETE FROM beats WHERE id = ?", (bid,))
        return cur.rowcount > 0


# --------------------------------------------------------------------------
# messages
# --------------------------------------------------------------------------


def _fetch_message(conn: sqlite3.Connection, message_id: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
    return _message_dict(row)


def add_message(
    conn: sqlite3.Connection,
    session_id: Any,
    *,
    role: Any,
    content: Any,
    lesson_id: Any = None,
    beat_id: Any = None,
    turn_id: Any = "",
    replying_to_teacher: Any = False,
    metadata: Any = None,
    message_id: Any = None,
) -> dict[str, Any]:
    """Append a chat/classroom message.  ``role`` is free-form lower-cased
    (``user``/``assistant``/``teacher``/``tutor``/``system`` are the expected
    values).  ``replying_to_teacher`` marks the learner answer that the
    teacher is waiting on; ``turn_id`` tags the live turn.  Messages are
    append-only here (no update/delete helpers) to keep chat history intact."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    clean_lesson = _optional_id(lesson_id, "lesson_id")
    clean_beat = _optional_id(beat_id, "beat_id")
    with conn:
        _require_session(conn, sid)
        if clean_lesson is not None:
            lesson = _fetch_lesson(conn, clean_lesson)
            if lesson is None or lesson["session_id"] != sid:
                raise ValueError("lesson_id does not belong to session_id")
        if clean_beat is not None:
            beat = _fetch_beat(conn, clean_beat)
            if beat is None or beat["session_id"] != sid:
                raise ValueError("beat_id does not belong to session_id")
        now = _now()
        mid = _new_id(message_id, "message_id")
        conn.execute(
            """
            INSERT INTO messages
                (id, session_id, lesson_id, beat_id, role, content, turn_id,
                 replying_to_teacher, metadata_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mid,
                sid,
                clean_lesson,
                clean_beat,
                _lower_str_field(role, "role", required=True),
                _str_field(content, "content", required=True, strip=False),
                _str_field(turn_id, "turn_id", max_len=200),
                _bool_field(replying_to_teacher, "replying_to_teacher"),
                _metadata_json(metadata),
                now,
            ),
        )
        return _fetch_message(conn, mid)  # type: ignore[return-value]


create_message = add_message


def get_message(conn: sqlite3.Connection, message_id: Any) -> dict[str, Any] | None:
    _ensure_schema(conn)
    return _fetch_message(conn, _str_field(message_id, "message_id", required=True, max_len=200))


def list_messages(
    conn: sqlite3.Connection,
    session_id: Any,
    *,
    lesson_id: Any = None,
    role: Any = None,
    limit: Any = 200,
    offset: Any = 0,
) -> list[dict[str, Any]]:
    """List a session's messages chronologically (oldest first)."""
    _ensure_schema(conn)
    sid = _str_field(session_id, "session_id", required=True, max_len=200)
    limit, offset = _limit_offset(limit, offset, max_limit=10000)
    sql = "SELECT * FROM messages WHERE session_id = ?"
    params: list[Any] = [sid]
    if lesson_id is not None:
        sql += " AND lesson_id = ?"
        params.append(_str_field(lesson_id, "lesson_id", required=True, max_len=200))
    if role is not None:
        sql += " AND role = ?"
        params.append(_lower_str_field(role, "role", required=True))
    sql += " ORDER BY created_at ASC, rowid ASC LIMIT ? OFFSET ?"
    params += [limit, offset]
    rows = conn.execute(sql, params).fetchall()
    return [_message_dict(r) for r in rows]  # type: ignore[misc]


# --------------------------------------------------------------------------
# Database wrapper (recommended API)
# --------------------------------------------------------------------------


class Database:
    """Thread-safe wrapper owning one connection and the full CRUD API.

    ``Database(path)`` opens/creates the file (or ``":memory:"``);
    ``Database(conn)`` / ``Database(conn=conn)`` wraps an existing
    ``sqlite3.Connection`` (which this object then does not close).
    Use as a context manager or call :meth:`close`.
    """

    def __init__(self, path_or_conn: Any = None, *, conn: sqlite3.Connection | None = None) -> None:
        self._lock = threading.RLock()
        self._closed = False
        if conn is not None:
            self._conn = conn
            self._owned = False
            _ensure_schema(self._conn)
        elif isinstance(path_or_conn, sqlite3.Connection):
            self._conn = path_or_conn
            self._owned = False
            _ensure_schema(self._conn)
        else:
            self._conn = connect(path_or_conn)
            self._owned = True

    # -- lifecycle ------------------------------------------------------
    @property
    def connection(self) -> sqlite3.Connection:
        """The underlying connection (escape hatch; prefer the methods)."""
        return self._conn

    @property
    def conn(self) -> sqlite3.Connection:
        return self._conn

    def _ensure_open(self) -> sqlite3.Connection:
        if self._closed:
            raise ValueError("database is closed")
        return self._conn

    def close(self) -> None:
        """Close the connection if this object opened it.  Idempotent."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._owned:
                self._conn.close()

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- sessions -------------------------------------------------------
    def create_session(self, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return create_session(self._ensure_open(), **kwargs)

    def get_session(self, session_id: Any) -> dict[str, Any] | None:
        with self._lock:
            return get_session(self._ensure_open(), session_id)

    def list_sessions(self, *, limit: Any = 100, offset: Any = 0) -> list[dict[str, Any]]:
        with self._lock:
            return list_sessions(self._ensure_open(), limit=limit, offset=offset)

    def update_session(self, session_id: Any, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            return update_session(self._ensure_open(), session_id, **fields)

    def set_session_state(self, session_id: Any, state: Any, **kwargs: Any) -> dict[str, Any] | None:
        with self._lock:
            return set_session_state(self._ensure_open(), session_id, state, **kwargs)

    def delete_session(self, session_id: Any) -> bool:
        with self._lock:
            return delete_session(self._ensure_open(), session_id)

    # -- sources ----------------------------------------------------------
    def create_source(self, session_id: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return create_source(self._ensure_open(), session_id, **kwargs)

    def get_source(self, source_id: Any) -> dict[str, Any] | None:
        with self._lock:
            return get_source(self._ensure_open(), source_id)

    def list_sources(self, session_id: Any, **kwargs: Any) -> list[dict[str, Any]]:
        with self._lock:
            return list_sources(self._ensure_open(), session_id, **kwargs)

    def update_source(self, source_id: Any, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            return update_source(self._ensure_open(), source_id, **fields)

    def set_source_selected(self, source_id: Any, selected: Any) -> dict[str, Any] | None:
        with self._lock:
            return set_source_selected(self._ensure_open(), source_id, selected)

    def delete_source(self, source_id: Any) -> bool:
        with self._lock:
            return delete_source(self._ensure_open(), source_id)

    # -- chunks -----------------------------------------------------------
    def create_chunk(self, session_id: Any, source_id: Any, text: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return create_chunk(self._ensure_open(), session_id, source_id, text, **kwargs)

    add_chunk = create_chunk

    def create_chunks(self, session_id: Any, source_id: Any, chunks: Any) -> list[dict[str, Any]]:
        with self._lock:
            return create_chunks(self._ensure_open(), session_id, source_id, chunks)

    add_chunks = create_chunks

    def get_chunk(self, chunk_id: Any) -> dict[str, Any] | None:
        with self._lock:
            return get_chunk(self._ensure_open(), chunk_id)

    def list_chunks(self, session_id: Any, **kwargs: Any) -> list[dict[str, Any]]:
        with self._lock:
            return list_chunks(self._ensure_open(), session_id, **kwargs)

    def update_chunk(self, chunk_id: Any, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            return update_chunk(self._ensure_open(), chunk_id, **fields)

    def delete_chunk(self, chunk_id: Any) -> bool:
        with self._lock:
            return delete_chunk(self._ensure_open(), chunk_id)

    def search_chunks(self, session_id: Any, query: Any, **kwargs: Any) -> list[dict[str, Any]]:
        with self._lock:
            return search_chunks(self._ensure_open(), session_id, query, **kwargs)

    # -- lessons ------------------------------------------------------------
    def create_lesson(self, session_id: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return create_lesson(self._ensure_open(), session_id, **kwargs)

    def create_lessons(self, session_id: Any, lessons: Any) -> list[dict[str, Any]]:
        with self._lock:
            return create_lessons(self._ensure_open(), session_id, lessons)

    def get_lesson(self, lesson_id: Any) -> dict[str, Any] | None:
        with self._lock:
            return get_lesson(self._ensure_open(), lesson_id)

    def list_lessons(self, session_id: Any, **kwargs: Any) -> list[dict[str, Any]]:
        with self._lock:
            return list_lessons(self._ensure_open(), session_id, **kwargs)

    def update_lesson(self, lesson_id: Any, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            return update_lesson(self._ensure_open(), lesson_id, **fields)

    def reorder_lessons(self, session_id: Any, lesson_ids: Any) -> list[dict[str, Any]]:
        with self._lock:
            return reorder_lessons(self._ensure_open(), session_id, lesson_ids)

    def delete_lesson(self, lesson_id: Any) -> bool:
        with self._lock:
            return delete_lesson(self._ensure_open(), lesson_id)

    # -- beats --------------------------------------------------------------
    def create_beat(self, session_id: Any, lesson_id: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return create_beat(self._ensure_open(), session_id, lesson_id, **kwargs)

    def create_beats(self, session_id: Any, lesson_id: Any, beats: Any) -> list[dict[str, Any]]:
        with self._lock:
            return create_beats(self._ensure_open(), session_id, lesson_id, beats)

    def get_beat(self, beat_id: Any) -> dict[str, Any] | None:
        with self._lock:
            return get_beat(self._ensure_open(), beat_id)

    def list_beats(self, lesson_id: Any, **kwargs: Any) -> list[dict[str, Any]]:
        with self._lock:
            return list_beats(self._ensure_open(), lesson_id, **kwargs)

    def update_beat(self, beat_id: Any, **fields: Any) -> dict[str, Any] | None:
        with self._lock:
            return update_beat(self._ensure_open(), beat_id, **fields)

    def set_beat_status(self, beat_id: Any, status: Any) -> dict[str, Any] | None:
        with self._lock:
            return set_beat_status(self._ensure_open(), beat_id, status)

    def delete_beat(self, beat_id: Any) -> bool:
        with self._lock:
            return delete_beat(self._ensure_open(), beat_id)

    # -- messages -------------------------------------------------------------
    def add_message(self, session_id: Any, **kwargs: Any) -> dict[str, Any]:
        with self._lock:
            return add_message(self._ensure_open(), session_id, **kwargs)

    create_message = add_message

    def get_message(self, message_id: Any) -> dict[str, Any] | None:
        with self._lock:
            return get_message(self._ensure_open(), message_id)

    def list_messages(self, session_id: Any, **kwargs: Any) -> list[dict[str, Any]]:
        with self._lock:
            return list_messages(self._ensure_open(), session_id, **kwargs)


