"""Text chunking for Smashpaper ingestion (architecture: ``server/ingest/chunks.py``).

Standard-library only.  This module splits *already-extracted* text from
PDF, DOCX, PPTX, TXT and Markdown sources into bounded, overlapping chunks
that are ready to insert into the ``chunks`` table (see ``server/db.py``):
each chunk is a plain ``dict`` with ``source_id``, ``page_number``,
``position`` and ``text`` keys, plus a ``metadata`` dict carrying the
segment kind (page/slide/text), character offsets in the source text and
any caller-supplied metadata.  No database or network access happens here.

Extractors in ``server/main.py`` prefix PDF pages with ``[Page N]`` and
PPTX slides with ``[slideN]``; this module understands those markers (in
any case, with or without a space) and keeps the number on every chunk
that came from that page/slide.  Markers are metadata, so they are not
repeated in the chunk text.  Text before the first marker (and documents
with no markers, e.g. TXT/DOCX) gets ``page_number=None`` unless a start
page is supplied.

Example::

    chunks = chunk_text("[Page 1] Voltage is ... [Page 2] Current is ...",
                        source_id="src-1", chunk_size=1000, overlap=150)
    # [{"source_id": "src-1", "page_number": 1, "position": 0,
    #   "text": "Voltage is ...", "metadata": {...}}, ...]

Bounds: every chunk's ``text`` is at most ``chunk_size`` characters long.
At most ``max_chunks`` chunks are produced and at most ``max_chars``
characters of the source text are examined (``None`` disables either cap;
the defaults apply when the arguments are omitted).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, Iterator, NamedTuple

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_OVERLAP",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_MAX_CHUNKS",
    "DEFAULT_MAX_CHARS",
    "MAX_CHUNK_SIZE",
    "MAX_CHUNKS",
    "MAX_CHARS",
    "chunk_text",
    "iter_chunks",
    "split_text",
    "split_into_chunks",
    "make_chunks",
    "build_chunks",
    "create_chunks",
    "chunk_document",
    "chunk_segments",
    "chunk_pages",
    "chunks_from_text",
    "text_to_chunks",
    "parse_segments",
    "parse_pages",
    "split_pages",
    "split_by_page",
    "segment_text",
    "to_db_chunks",
    "to_database_chunks",
    "as_db_chunks",
]

DEFAULT_CHUNK_SIZE = 1000
"""Default maximum characters per chunk."""

DEFAULT_OVERLAP = 150
"""Default characters repeated between consecutive chunks of one segment."""

DEFAULT_CHUNK_OVERLAP = DEFAULT_OVERLAP

DEFAULT_MAX_CHUNKS = 500
"""Default cap on the number of chunks produced for one source."""

DEFAULT_MAX_CHARS = 180_000
"""Default cap on source characters examined for one source."""

MAX_CHUNK_SIZE = DEFAULT_CHUNK_SIZE
MAX_CHUNKS = DEFAULT_MAX_CHUNKS
MAX_CHARS = DEFAULT_MAX_CHARS

# Matches "[Page 3]", "[page3]", "[slide12]", "[Slide 4]" (from the PDF and
# PPTX extractors in server/main.py) and tolerant variants ("[Pages 3]",
# "[pg. 3]", "[Page 3/12]").
_MARKER_RE = re.compile(
    r"\[\s*(pages?|slides?|pg\.?)\s*[-#:]?\s*(\d+)\s*(?:/\s*\d+\s*)?\]",
    re.IGNORECASE,
)

_KIND_ALIASES = {"page": "page", "pages": "page", "pg": "page", "pg.": "page",
                 "slide": "slide", "slides": "slide"}

_WHITESPACE = " \t\r\n\v\f"


class _Segment(NamedTuple):
    kind: str | None  # "page", "slide", or None (unmarked preamble / whole text)
    page_number: int | None  # page or slide number; doubles as DB page_number
    start: int  # first content character in the source text
    end: int  # one past the last content character in the source text
    index: int  # 0-based ordinal among parsed segments
    marker: str | None  # original marker text, e.g. "[Page 3]"


# ---------------------------------------------------------------------------
# validation / parameter normalisation
# ---------------------------------------------------------------------------


def _check_int(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _pop_alias(kwargs: dict[str, Any], *names: str) -> Any:
    """Pop the first of ``names`` present in ``kwargs`` (alias handling)."""
    for name in names:
        if name in kwargs:
            return kwargs.pop(name)
    return None


def _pop_any(kwargs: dict[str, Any], *names: str) -> tuple[bool, Any]:
    for name in names:
        if name in kwargs:
            return True, kwargs.pop(name)
    return False, None


def _normalise_sizes(
    chunk_size: Any,
    overlap: Any,
    max_chunks: Any,
    max_chars: Any,
    kwargs: dict[str, Any],
) -> tuple[int, int, int | None, int | None]:
    """Resolve size/overlap/cap parameters (including common aliases)."""
    present, value = _pop_any(
        kwargs,
        "max_chunk_size", "max_chunk_chars", "chunk_chars",
        "max_chars_per_chunk", "chars_per_chunk", "size",
    )
    if present:
        chunk_size = value
    present, value = _pop_any(
        kwargs,
        "chunk_overlap", "overlap_chars", "overlap_size", "overlap_length",
    )
    if present:
        overlap = value
    present, value = _pop_any(
        kwargs, "max_num_chunks", "max_chunk_count", "chunk_limit", "limit",
    )
    if present:
        max_chunks = value
    present, value = _pop_any(
        kwargs,
        "max_total_chars", "max_input_chars", "max_characters",
        "max_total_characters", "total_char_limit", "character_limit",
        "input_limit",
    )
    if present:
        max_chars = value

    if chunk_size is None:
        chunk_size = DEFAULT_CHUNK_SIZE
    chunk_size = _check_int("chunk_size", chunk_size, minimum=1)
    if overlap is None:
        overlap = DEFAULT_OVERLAP
    overlap = _check_int("overlap", overlap, minimum=0)
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    if max_chunks is not None:
        max_chunks = _check_int("max_chunks", max_chunks, minimum=1)
    if max_chars is not None:
        max_chars = _check_int("max_chars", max_chars, minimum=1)
    return chunk_size, overlap, max_chunks, max_chars


def _clean_id(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


# Keys accepted for a caller-supplied start page (page_number of unmarked text).
_START_PAGE_ALIASES = (
    "start_page_number", "start_page", "initial_page", "first_page_number",
    "initial_page_number",
)


# ---------------------------------------------------------------------------
# page/slide segmentation
# ---------------------------------------------------------------------------


def _coerce_text(text: Any) -> str:
    if isinstance(text, (bytes, bytearray)):
        return bytes(text).decode("utf-8-sig", errors="replace")
    if isinstance(text, str):
        return text
    raise TypeError("text must be a string")


def _segments_from_text(text: str, default_page: int | None) -> list[_Segment]:
    """Split ``text`` at ``[Page N]`` / ``[slideN]`` markers."""
    matches = list(_MARKER_RE.finditer(text))
    raw: list[tuple[str | None, int | None, int, int, str | None]] = []
    if not matches:
        raw.append((None, default_page, 0, len(text), None))
    else:
        first = matches[0]
        if first.start() > 0:
            raw.append((None, default_page, 0, first.start(), None))
        for i, match in enumerate(matches):
            kind = _KIND_ALIASES[match.group(1).lower()]
            number = int(match.group(2))
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            raw.append((kind, number, match.end(), end, match.group(0)))

    segments: list[_Segment] = []
    for index, (kind, number, start, end, marker) in enumerate(raw):
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        segments.append(_Segment(kind, number, start, end, index, marker))
    return segments


def parse_segments(text: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Split extracted text into page/slide segments at bracket markers.

    Returns one dict per segment (including empty ones) with ``kind``
    (``"page"``/``"slide"``/``None``), ``page_number`` (the slide number
    for slides), ``slide_number`` (set for slides, else ``None``),
    ``text`` (marker removed, stripped), ``char_start``/``char_end``
    offsets into the original text, ``segment_index`` and ``marker``.

    ``start_page_number=`` (aliases: ``start_page``, ``initial_page``,
    ``first_page_number``) sets the page number of text that appears
    before any marker; it defaults to ``None`` (unknown).
    """
    _, default_page = _pop_any(kwargs, *_START_PAGE_ALIASES, "page_number")
    if default_page is not None:
        default_page = _check_int("start_page_number", default_page, minimum=0)
    if kwargs:
        raise TypeError(f"unexpected argument(s): {sorted(kwargs)}")
    source = _coerce_text(text)
    return [
        {
            "kind": seg.kind,
            "page_number": seg.page_number,
            "slide_number": seg.page_number if seg.kind == "slide" else None,
            "text": source[seg.start : seg.end],
            "char_start": seg.start,
            "char_end": seg.end,
            "segment_index": seg.index,
            "marker": seg.marker,
        }
        for seg in _segments_from_text(source, default_page)
    ]


parse_pages = parse_segments
split_pages = parse_segments
split_by_page = parse_segments
segment_text = parse_segments


def _sequence_to_marked_text(items: Iterable[Any], *, slide_kind: bool) -> str:
    """Join per-page/per-slide items into marker-prefixed text for parsing."""
    parts: list[str] = []
    for i, item in enumerate(items):
        number: int | None = None
        kind = "slide" if slide_kind else "page"
        body: Any = item
        if isinstance(item, Mapping):
            body = item.get("text", item.get("content", item.get("body", "")))
            slide = item.get("slide_number", item.get("slide"))
            page = item.get("page_number", item.get("page"))
            if slide is not None:
                kind, number = "slide", slide
            elif page is not None:
                number = page
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            a, b = item
            if isinstance(a, int) and not isinstance(a, bool):
                number, body = a, b
            elif isinstance(b, int) and not isinstance(b, bool):
                number, body = b, a
            else:
                body = a
        if number is None:
            number = i + 1
        number = _check_int("page_number", number, minimum=0)
        label = f"Slide {number}" if kind == "slide" else f"Page {number}"
        parts.append(f"[{label}] {_coerce_text(body)}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# core chunking
# ---------------------------------------------------------------------------


def _last_whitespace(s: str, lo: int, hi: int) -> int:
    return max(s.rfind(ch, lo, hi) for ch in _WHITESPACE)


def _chunk_spans(s: str, chunk_size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """Yield ``(start, end)`` slices of stripped ``s`` per chunk.

    Every slice is at most ``chunk_size`` characters.  Breaks prefer
    whitespace (word boundaries) when one lies in the second half of the
    window; long words are hard-cut so the bound always holds.  With
    ``overlap > 0`` the next slice starts ``overlap`` characters before
    the previous slice ends (snapped back to a word boundary inside the
    overlap region when one is available), so consecutive chunks overlap.
    """
    n = len(s)
    start = 0
    while start < n:
        while start < n and s[start].isspace():
            start += 1
        if start >= n:
            break
        end = min(start + chunk_size, n)
        if end < n and not s[end].isspace() and not s[end - 1].isspace():
            w = _last_whitespace(s, start, end)
            if w >= start + max(1, chunk_size // 2):
                end = w
        a, b = start, end
        while a < b and s[a].isspace():
            a += 1
        while b > a and s[b - 1].isspace():
            b -= 1
        if a >= b:  # defensive: whitespace-only window
            start = end + 1
            continue
        yield a, b
        if end >= n:
            break
        if overlap == 0:
            nxt = b
        else:
            desired = b - overlap
            if desired <= a:
                nxt = a + max(1, (b - a) // 2)
                if nxt >= b:
                    nxt = b - 1 if b - 1 > a else a + 1
            else:
                nxt = desired
                lo = max(a, desired - overlap)
                w = _last_whitespace(s, lo, desired)
                if w != -1:
                    candidate = w + 1
                    if a < candidate < b and candidate <= desired:
                        nxt = candidate
        if nxt <= a:
            nxt = a + 1
        start = nxt


def iter_chunks(
    text: Any,
    source_id: Any = None,
    chunk_size: Any = DEFAULT_CHUNK_SIZE,
    overlap: Any = DEFAULT_OVERLAP,
    max_chunks: Any = DEFAULT_MAX_CHUNKS,
    max_chars: Any = DEFAULT_MAX_CHARS,
    *,
    session_id: Any = None,
    metadata: Any = None,
    start_position: Any = 0,
    start_page_number: Any = None,
    source_kind: Any = None,
    **kwargs: Any,
) -> Iterator[dict[str, Any]]:
    """Yield database-ready chunk dicts for ``text`` one at a time.

    ``text`` is extracted text (``str`` or UTF-8 ``bytes``), a single
    segment ``dict`` with ``text``/``page_number``, or a sequence of
    per-page/per-slide items (strings, ``(number, text)`` pairs, or dicts
    with ``text`` and ``page_number``/``slide_number``) numbered from 1.

    Each yielded dict has ``source_id``, ``page_number`` (slide number for
    slide segments, else ``None`` when unknown), ``position`` (0-based,
    sequential within the source), ``text`` (at most ``chunk_size``
    characters, page/slide markers removed) and ``metadata`` with
    ``kind``, ``segment_index``, ``char_start``/``char_end`` offsets into
    the (possibly ``max_chars``-truncated) source text, plus caller
    ``metadata`` merged in.  Slide chunks also carry a top-level
    ``slide_number``; ``session_id`` is included when supplied.

    ``max_chunks`` caps the number of chunks and ``max_chars`` caps the
    source characters examined; ``None`` disables a cap.  Aliases such as
    ``max_chunk_size=``, ``chunk_overlap=`` and ``max_total_chars=`` are
    accepted via ``**kwargs``.  Invalid sizes raise ``TypeError`` /
    ``ValueError``.
    """
    # --- aliases / extra keyword handling ---------------------------------
    present, value = _pop_any(kwargs, "source", "src_id", "file_id", "document_id", "doc_id")
    if present and source_id is None:
        source_id = value
    present, value = _pop_any(kwargs, "session", "sessionId")
    if present and session_id is None:
        session_id = value
    if "page_number" in kwargs and start_page_number is None:
        start_page_number = kwargs.pop("page_number")
    present, value = _pop_any(kwargs, *_START_PAGE_ALIASES, "initial_page_number")
    if present and start_page_number is None:
        start_page_number = value
    present, value = _pop_any(kwargs, "start_position", "position_offset", "initial_position")
    if present:
        start_position = value
    present, value = _pop_any(kwargs, "kind", "file_type", "file_kind", "doc_type")
    if present and source_kind is None:
        source_kind = value
    present, value = _pop_any(kwargs, "extra_metadata", "chunk_metadata")
    if present and metadata is None:
        metadata = value
    chunk_size, overlap, max_chunks, max_chars = _normalise_sizes(
        chunk_size, overlap, max_chunks, max_chars, kwargs
    )
    if kwargs:
        raise TypeError(f"unexpected argument(s): {sorted(kwargs)}")
    position = _check_int("start_position", start_position, minimum=0)
    if start_page_number is not None:
        start_page_number = _check_int("start_page_number", start_page_number, minimum=0)
    source_id = _clean_id(source_id, "source_id")
    session_id = _clean_id(session_id, "session_id")
    kind_label = str(source_kind).strip().lower() if source_kind is not None else None
    extra_metadata: dict[str, Any] = {}
    if metadata is not None:
        if not isinstance(metadata, Mapping):
            raise TypeError("metadata must be a dict or None")
        extra_metadata = dict(metadata)

    # --- obtain source text + segments ------------------------------------
    if isinstance(text, Mapping):
        items: Iterable[Any] = [text]
        source_text = _sequence_to_marked_text(items, slide_kind=False)
    elif isinstance(text, (list, tuple)):
        slide_kind = kind_label in {"pptx", "ppt", "slide", "slides", "presentation"}
        source_text = _sequence_to_marked_text(text, slide_kind=slide_kind)
    else:
        source_text = _coerce_text(text)
    if max_chars is not None:
        source_text = source_text[:max_chars]

    segments = _segments_from_text(source_text, start_page_number)

    # --- emit chunks --------------------------------------------------------
    emitted = 0
    for seg in segments:
        if max_chunks is not None and emitted >= max_chunks:
            return
        segment_text = source_text[seg.start : seg.end]
        if not segment_text.strip():
            continue
        for a, b in _chunk_spans(segment_text, chunk_size, overlap):
            if max_chunks is not None and emitted >= max_chunks:
                return
            chunk_metadata = dict(extra_metadata)
            chunk_metadata.update(
                {
                    "kind": seg.kind or "text",
                    "page_number": seg.page_number,
                    "segment_index": seg.index,
                    "position": position,
                    "char_start": seg.start + a,
                    "char_end": seg.start + b,
                    "start_offset": seg.start + a,
                    "end_offset": seg.start + b,
                }
            )
            if seg.kind == "slide":
                chunk_metadata["slide_number"] = seg.page_number
            if seg.marker is not None:
                chunk_metadata["marker"] = seg.marker
            if kind_label is not None:
                chunk_metadata["source_kind"] = kind_label
            if session_id is not None:
                chunk_metadata["session_id"] = session_id

            chunk: dict[str, Any] = {
                "source_id": source_id,
                "page_number": seg.page_number,
            }
            if seg.kind == "slide":
                chunk["slide_number"] = seg.page_number
            if session_id is not None:
                chunk["session_id"] = session_id
            chunk["position"] = position
            chunk["text"] = segment_text[a:b]
            chunk["metadata"] = chunk_metadata
            yield chunk
            position += 1
            emitted += 1


def chunk_text(
    text: Any,
    source_id: Any = None,
    chunk_size: Any = DEFAULT_CHUNK_SIZE,
    overlap: Any = DEFAULT_OVERLAP,
    max_chunks: Any = DEFAULT_MAX_CHUNKS,
    max_chars: Any = DEFAULT_MAX_CHARS,
    *,
    session_id: Any = None,
    metadata: Any = None,
    start_position: Any = 0,
    start_page_number: Any = None,
    source_kind: Any = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Split extracted text into bounded, overlapping, DB-ready chunk dicts.

    See :func:`iter_chunks` for the full contract.  Empty or
    whitespace-only text yields ``[]``.
    """
    return list(
        iter_chunks(
            text,
            source_id,
            chunk_size,
            overlap,
            max_chunks,
            max_chars,
            session_id=session_id,
            metadata=metadata,
            start_position=start_position,
            start_page_number=start_page_number,
            source_kind=source_kind,
            **kwargs,
        )
    )


# ---------------------------------------------------------------------------
# flexible aliases (tolerate (text, source_id) and (source_id, text) orders)
# ---------------------------------------------------------------------------


def _looks_like_id(value: Any) -> bool:
    return isinstance(value, str) and 1 <= len(value) <= 200 and not any(c.isspace() for c in value)


def _looks_like_text(value: Any) -> bool:
    if isinstance(value, (Mapping, list, tuple)):
        return True
    return isinstance(value, str) and (any(c.isspace() for c in value) or len(value) > 200)


def _flexible_chunk(args: tuple[Any, ...], kwargs: dict[str, Any], *, text_first: bool) -> list[dict[str, Any]]:
    kwargs = dict(kwargs)
    _, text_kw = _pop_any(kwargs, "text", "content", "body", "document")
    source_id = kwargs.pop("source_id", None)
    if source_id is None:
        _, source_id = _pop_any(kwargs, "source", "src_id", "file_id", "document_id", "doc_id")
    session_id = kwargs.pop("session_id", None)
    if session_id is None:
        _, session_id = _pop_any(kwargs, "session")

    strings: list[Any] = []
    ints: list[int] = []
    for arg in args:
        if isinstance(arg, int) and not isinstance(arg, bool):
            ints.append(arg)
        else:
            strings.append(arg)

    text = text_kw
    text_index: int | None = None
    if text is None and strings:
        for i, candidate in enumerate(strings):
            if _looks_like_text(candidate) and not _looks_like_id(candidate):
                text_index = i
                break
        if text_index is None:
            # All short tokens: fall back to this wrapper's documented order.
            text_index = 0 if text_first else min(1, len(strings) - 1)
        text = strings.pop(text_index)

    remaining = strings  # ids, in caller order
    if text_index is None:
        # Text came from kwargs; remaining positionals are ids (source first).
        if remaining and source_id is None:
            source_id = remaining.pop(0)
        if remaining and session_id is None:
            session_id = remaining.pop(0)
    elif text_index == 0:
        # (text, source_id[, session_id])
        if remaining and source_id is None:
            source_id = remaining.pop(0)
        if remaining and session_id is None:
            session_id = remaining.pop(0)
    else:
        # Ids precede the text: one id is the source, two are (session, source).
        if len(remaining) >= 2:
            if session_id is None:
                session_id = remaining.pop(0)
            if source_id is None:
                source_id = remaining.pop(0)
        elif remaining and source_id is None:
            source_id = remaining.pop(0)
        if remaining and session_id is None:
            session_id = remaining.pop(0)

    if ints:
        kwargs.setdefault("chunk_size", ints[0])
    if len(ints) > 1:
        kwargs.setdefault("overlap", ints[1])
    if text is None:
        raise TypeError("text is required")
    return chunk_text(text, source_id, session_id=session_id, **kwargs)


def split_text(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Alias for :func:`chunk_text`, as ``split_text(text, source_id, ...)``."""
    return _flexible_chunk(args, kwargs, text_first=True)


def split_into_chunks(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Alias for :func:`chunk_text` (``text`` first)."""
    return _flexible_chunk(args, kwargs, text_first=True)


def chunks_from_text(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Alias for :func:`chunk_text` (``text`` first)."""
    return _flexible_chunk(args, kwargs, text_first=True)


def text_to_chunks(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Alias for :func:`chunk_text` (``text`` first)."""
    return _flexible_chunk(args, kwargs, text_first=True)


def chunk_document(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Alias for :func:`chunk_text` (``text`` first)."""
    return _flexible_chunk(args, kwargs, text_first=True)


def make_chunks(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Alias for :func:`chunk_text`, as ``make_chunks(source_id, text, ...)``."""
    return _flexible_chunk(args, kwargs, text_first=False)


def build_chunks(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Alias for :func:`chunk_text` (``source_id`` first)."""
    return _flexible_chunk(args, kwargs, text_first=False)


def create_chunks(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Alias for :func:`chunk_text` (``source_id`` first; no DB access)."""
    return _flexible_chunk(args, kwargs, text_first=False)


def chunk_segments(segments: Any, source_id: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
    """Chunk per-page/per-slide ``segments`` (see :func:`iter_chunks`)."""
    return chunk_text(segments, source_id, **kwargs)


def chunk_pages(pages: Any, source_id: Any = None, **kwargs: Any) -> list[dict[str, Any]]:
    """Chunk a sequence of page texts, numbering pages from 1."""
    return chunk_text(pages, source_id, **kwargs)


# ---------------------------------------------------------------------------
# database helpers (pure conversions; this module never touches a database)
# ---------------------------------------------------------------------------


def to_db_chunks(chunks: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Convert chunk dicts to the bulk-insert shape of ``server/db.py``.

    ``db.create_chunks(conn, session_id, source_id, items)`` accepts only
    ``text``, ``page_number``, ``position``, ``metadata`` and
    ``chunk_id``/``id`` per item, so ``source_id``/``session_id`` are
    dropped (they are passed as arguments there) while the slide number
    and offsets stay available inside ``metadata``.
    """
    out: list[dict[str, Any]] = []
    for chunk in chunks:
        metadata = dict(chunk.get("metadata") or {})
        if "slide_number" in chunk:
            metadata.setdefault("slide_number", chunk["slide_number"])
        if chunk.get("source_id") is not None:
            metadata.setdefault("source_id", chunk["source_id"])
        item: dict[str, Any] = {
            "text": chunk["text"],
            "page_number": chunk.get("page_number"),
            "position": chunk["position"],
            "metadata": metadata,
        }
        if chunk.get("chunk_id") is not None:
            item["chunk_id"] = chunk["chunk_id"]
        elif chunk.get("id") is not None:
            item["id"] = chunk["id"]
        out.append(item)
    return out


to_database_chunks = to_db_chunks
as_db_chunks = to_db_chunks
