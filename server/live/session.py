"""Live-class session state machine (architecture: ``server/live/session.py``).

Pure Python, standard library only.  This module owns *who has the floor*
in a live class and nothing else: no sockets, no FastAPI routes, no Sarvam
calls, no TTS/STT.  A future WebSocket route will parse browser messages
with :func:`parse_event`, hand them to :meth:`LiveSession.handle_event`,
and forward the envelopes the session tags back to the browser.

State machine (from the architecture doc)::

    TEACHING --student speaks--> LISTENING
    LISTENING --end of speech--> ANSWERING
    ANSWERING --answer done--> RESUMING
    RESUMING --bridge line--> TEACHING
    TEACHING --teacher asks--> WAITING
    WAITING --voice or chat--> ANSWERING

plus a ``PAUSED`` overlay: pause remembers the state it came from and
resume returns to it.  A student speaking (``interrupt`` / first ``audio``
chunk) barges in from TEACHING, ANSWERING or RESUMING into LISTENING.

Browser -> server event types: ``start``, ``audio``, ``chat``, ``pause``,
``resume``, ``beat_done``, ``interrupt``.  Every message (incoming or
outgoing) is an envelope carrying ``session_id`` and ``turn_id``::

    {"type": "beat", "session_id": "s1", "turn_id": 4, ...payload...}

``turn_id`` is a monotonically increasing integer (never reused, never
decreasing within a session).  It starts at 0, ``start`` moves it to 1,
and it increments on every change of floor: entering LISTENING (which
invalidates the teacher's in-flight audio), entering ANSWERING, pausing,
resuming, and re-entering TEACHING after the bridge line.  ``beat_done``
within TEACHING and private chat during TEACHING do not bump it.  An
incoming message whose ``turn_id`` is below the current one is stale
(left-over TTS audio from an interrupted turn) and is rejected with
:class:`StaleTurnError`; a ``turn_id`` from the future is rejected too.

When a student interrupts, the session saves the beat/op position being
played (``beat_id`` / ``beat_index`` / ``op_index`` -- the browser reports
exactly where audio and drawing stopped).  After the answer and the
bridge line, TEACHING resumes with that position restored so the
interrupted beat can replay.

Example (also exercised by :func:`run_self_check`)::

    >>> s = LiveSession(session_id="s1")
    >>> r = s.handle_event({"type": "start", "beat_id": "l1-b3", "beat_index": 2})
    >>> r.state.value
    'TEACHING'
    >>> s.handle_event({"type": "interrupt", "op_index": 4}).state.value
    'LISTENING'
    >>> s.turn_id
    2
    >>> s.interrupted_position.to_dict()
    {'beat_id': 'l1-b3', 'beat_index': 2, 'op_index': 4}
    >>> s.handle_event({"type": "audio", "data": b"\\x00", "final": True,
    ...                 "transcript": "Why is it 9 V?"}).state.value
    'ANSWERING'
    >>> s.finish_answering().state.value
    'RESUMING'
    >>> s.finish_resuming().state.value
    'TEACHING'
    >>> s.op_index
    4
"""

from __future__ import annotations

import base64
import copy
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar, Mapping

__all__ = [
    # states
    "SessionState",
    "LiveState",
    "State",
    "TRANSITIONS",
    "ALLOWED_TRANSITIONS",
    "CLIENT_EVENT_TYPES",
    # errors
    "SessionError",
    "LiveSessionError",
    "EventValidationError",
    "ValidationError",
    "InvalidTransitionError",
    "InvalidStateError",
    "StaleTurnError",
    "FutureTurnError",
    "SessionMismatchError",
    # positions / envelopes
    "BeatPosition",
    "PlaybackPosition",
    "InterruptedPosition",
    "Envelope",
    "TaggedEnvelope",
    "MessageEnvelope",
    "SessionEnvelope",
    # events
    "ClientEvent",
    "IncomingEvent",
    "BrowserEvent",
    "LiveEvent",
    "Event",
    "StartEvent",
    "AudioEvent",
    "PauseEvent",
    "ResumeEvent",
    "BeatDoneEvent",
    "ChatEvent",
    "InterruptEvent",
    "parse_event",
    "parse_client_event",
    "validate_event",
    "event_from_dict",
    # session
    "LiveSession",
    "Session",
    "create_session",
    "HandleResult",
    "TransitionResult",
    "run_self_check",
    "self_check",
]

# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------


class SessionState(str, Enum):
    """Live-class floor states.  Values are the canonical wire names."""

    TEACHING = "TEACHING"
    LISTENING = "LISTENING"
    ANSWERING = "ANSWERING"
    RESUMING = "RESUMING"
    WAITING = "WAITING"
    PAUSED = "PAUSED"

    @classmethod
    def coerce(cls, value: Any) -> "SessionState":
        return _coerce_state(value)


LiveState = SessionState
State = SessionState

# Floor-change graph.  Self-transitions (e.g. beat_done inside TEACHING)
# are always allowed and handled by the event handlers, not listed here.
# PAUSED is reachable from every floor state; resume returns to the
# remembered state, so PAUSED lists every floor state.
TRANSITIONS: dict[SessionState, frozenset[SessionState]] = {
    SessionState.TEACHING: frozenset(
        {SessionState.LISTENING, SessionState.ANSWERING, SessionState.WAITING, SessionState.PAUSED}
    ),
    SessionState.LISTENING: frozenset({SessionState.ANSWERING, SessionState.PAUSED}),
    SessionState.ANSWERING: frozenset(
        {SessionState.RESUMING, SessionState.LISTENING, SessionState.PAUSED}
    ),
    SessionState.RESUMING: frozenset(
        {SessionState.TEACHING, SessionState.LISTENING, SessionState.PAUSED}
    ),
    SessionState.WAITING: frozenset(
        {SessionState.ANSWERING, SessionState.LISTENING, SessionState.PAUSED}
    ),
    SessionState.PAUSED: frozenset(
        {
            SessionState.TEACHING,
            SessionState.LISTENING,
            SessionState.ANSWERING,
            SessionState.RESUMING,
            SessionState.WAITING,
            SessionState.PAUSED,
        }
    ),
}
ALLOWED_TRANSITIONS = TRANSITIONS

CLIENT_EVENT_TYPES = frozenset(
    {"start", "audio", "chat", "pause", "resume", "beat_done", "interrupt"}
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SessionError(Exception):
    """Base class for every error raised by this module."""


LiveSessionError = SessionError


class EventValidationError(SessionError, ValueError):
    """A message/event failed typed validation (bad type, missing or
    out-of-range field, unknown event type, mismatched envelope tag)."""


ValidationError = EventValidationError


class InvalidTransitionError(EventValidationError):
    """The event/method is not allowed in the session's current state."""


InvalidStateError = InvalidTransitionError


class StaleTurnError(EventValidationError):
    """``turn_id`` is older than the session's current turn: the message
    belongs to an interrupted speaking turn and must be dropped."""


class FutureTurnError(StaleTurnError):
    """``turn_id`` is ahead of the session's current turn (also rejected:
    the server is the only side that mints turn ids)."""


class SessionMismatchError(EventValidationError):
    """``session_id`` does not belong to this session."""


# ---------------------------------------------------------------------------
# Small coercion / validation helpers (shared by events and the session)
# ---------------------------------------------------------------------------


def _coerce_state(value: Any) -> SessionState:
    if isinstance(value, SessionState):
        return value
    if isinstance(value, str):
        key = value.strip().upper().replace("-", "_").replace(" ", "_")
        try:
            return SessionState[key]
        except KeyError:
            pass
        for member in SessionState:
            if member.value == key:
                return member
    raise EventValidationError(
        f"invalid state {value!r}; expected one of {[s.value for s in SessionState]}"
    )


def _coerce_int(value: Any, field_name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool):
        raise EventValidationError(f"{field_name} must be an integer, not a boolean")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not value.is_integer():
            raise EventValidationError(f"{field_name} must be an integer")
        number = int(value)
    elif isinstance(value, str):
        text = value.strip()
        digits = text[1:] if text.startswith("-") else text
        if not digits.isdigit():
            raise EventValidationError(f"{field_name} must be an integer")
        number = int(text)
    else:
        raise EventValidationError(f"{field_name} must be an integer")
    if minimum is not None and number < minimum:
        raise EventValidationError(f"{field_name} must be at least {minimum}")
    return number


def _coerce_nonnegative_int(value: Any, field_name: str) -> int:
    return _coerce_int(value, field_name, minimum=0)


def _coerce_bool(value: Any, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes"}:
            return True
        if lowered in {"false", "0", "no"}:
            return False
    raise EventValidationError(f"{field_name} must be a boolean")


def _coerce_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EventValidationError(f"{field_name} must be a non-empty string")
    return value.strip()


def _coerce_optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise EventValidationError(f"{field_name} must be a string")
    return value


def _get(payload: Mapping[str, Any], *names: str) -> Any:
    """First present, non-None value among ``names`` (aliases)."""
    for name in names:
        if name in payload and payload[name] is not None:
            return payload[name]
    return None


_BEAT_ID_KEYS = ("beat_id", "beatId", "current_beat_id", "beat")
_BEAT_INDEX_KEYS = ("beat_index", "beatIndex", "beat_number", "beat_no", "index")
_OP_INDEX_KEYS = (
    "op_index",
    "opIndex",
    "op_position",
    "operation_index",
    "op",
    "draw_index",
    "drawing_index",
    "op_number",
)


def _position_fields_from(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """Pull canonical beat_id/beat_index/op_index out of any mapping."""
    out: dict[str, Any] = {}
    beat = mapping.get("beat")
    if isinstance(beat, Mapping):
        beat_id = _get(beat, "beat_id", "beatId", "id")
        if beat_id is not None:
            out["beat_id"] = beat_id
        beat_index = _get(beat, "beat_index", "beatIndex", "index")
        if beat_index is not None:
            out["beat_index"] = beat_index
        op_index = _get(beat, *_OP_INDEX_KEYS)
        if op_index is not None:
            out["op_index"] = op_index
    if "beat_id" not in out:
        value = _get(mapping, *_BEAT_ID_KEYS)
        if isinstance(value, str):
            out["beat_id"] = value
    if "beat_index" not in out:
        value = _get(mapping, *_BEAT_INDEX_KEYS)
        if value is not None and not isinstance(value, bool):
            out["beat_index"] = value
    if "op_index" not in out:
        value = _get(mapping, *_OP_INDEX_KEYS)
        if value is not None and not isinstance(value, bool):
            out["op_index"] = value
    return out


def _extract_position(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Canonical position fields from a payload, including nested
    ``{"position": {...}}`` / ``{"beat_position": {...}}`` /
    ``{"progress": {...}}`` objects and a bare ``{"position": <int>}``
    (the within-beat op position the browser saved at interrupt time)."""
    out: dict[str, Any] = {}
    for key in ("position", "beat_position", "progress", "playback"):
        nested = payload.get(key)
        if isinstance(nested, Mapping):
            for name, value in _position_fields_from(nested).items():
                out.setdefault(name, value)
    for name, value in _position_fields_from(payload).items():
        out.setdefault(name, value)
    bare = payload.get("position")
    if isinstance(bare, int) and not isinstance(bare, bool) and "op_index" not in out:
        out["op_index"] = bare
    return out


def _validate_position_fields(
    beat_id: Any, beat_index: Any, op_index: Any
) -> tuple[str | None, int | None, int | None]:
    clean_beat_id = None if beat_id is None else _coerce_id(beat_id, "beat_id")
    clean_index = (
        None if beat_index is None else _coerce_nonnegative_int(beat_index, "beat_index")
    )
    clean_op = None if op_index is None else _coerce_nonnegative_int(op_index, "op_index")
    return clean_beat_id, clean_index, clean_op


def _audio_length(data: Any) -> int:
    if data is None:
        return 0
    if isinstance(data, (bytes, bytearray, memoryview)):
        return len(data)
    if isinstance(data, str):
        try:
            return len(base64.b64decode(data, validate=True))
        except (ValueError, base64.binascii.Error):
            return len(data.encode("utf-8"))
    return 0


# ---------------------------------------------------------------------------
# Beat position
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BeatPosition:
    """Where playback was at some instant: which beat, which op in it."""

    beat_id: str | None = None
    beat_index: int | None = None
    op_index: int = 0

    def __post_init__(self) -> None:
        beat_id, beat_index, op_index = _validate_position_fields(
            self.beat_id, self.beat_index, self.op_index
        )
        object.__setattr__(self, "beat_id", beat_id)
        object.__setattr__(self, "beat_index", beat_index)
        object.__setattr__(self, "op_index", 0 if op_index is None else op_index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "beat_id": self.beat_id,
            "beat_index": self.beat_index,
            "op_index": self.op_index,
        }

    @classmethod
    def from_dict(cls, value: Any) -> "BeatPosition":
        if isinstance(value, BeatPosition):
            return value
        if isinstance(value, Mapping):
            fields = _extract_position(value)
            return cls(
                beat_id=fields.get("beat_id"),
                beat_index=fields.get("beat_index"),
                op_index=fields.get("op_index", 0),
            )
        raise EventValidationError("position must be a BeatPosition or a dict")


PlaybackPosition = BeatPosition
InterruptedPosition = BeatPosition


# ---------------------------------------------------------------------------
# Envelopes: every wire message carries session_id + turn_id
# ---------------------------------------------------------------------------


class Envelope:
    """A ``{"type", "session_id", "turn_id", ...payload}`` wire message.

    ``payload`` fields are flattened into :meth:`to_dict` output next to
    the three tag keys.  Instances double as read-only mappings over that
    flattened dict.
    """

    def __init__(
        self,
        type: str,
        session_id: str,
        turn_id: Any,
        payload: Mapping[str, Any] | None = None,
        **fields: Any,
    ):
        if not isinstance(type, str) or not type.strip():
            raise EventValidationError("envelope type must be a non-empty string")
        self.type = type.strip()
        self.session_id = _coerce_id(session_id, "session_id")
        self.turn_id = _coerce_nonnegative_int(turn_id, "turn_id")
        merged: dict[str, Any] = {}
        if payload is not None:
            if not isinstance(payload, Mapping):
                raise EventValidationError("envelope payload must be a dict")
            merged.update(copy.deepcopy(dict(payload)))
        merged.update(copy.deepcopy(fields))
        for reserved in ("type", "session_id", "turn_id"):
            if reserved in merged:
                raise EventValidationError(
                    f"envelope payload may not redefine {reserved!r}; "
                    "pass it as a tag instead"
                )
        self.payload: dict[str, Any] = merged

    # -- mapping-ish views -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": self.type,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
        }
        out.update(copy.deepcopy(self.payload))
        return out

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def keys(self):  # type: ignore[override]
        return self.to_dict().keys()

    def items(self):  # type: ignore[override]
        return self.to_dict().items()

    def values(self):  # type: ignore[override]
        return self.to_dict().values()

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __contains__(self, key: Any) -> bool:
        return key in self.to_dict()

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Envelope):
            return self.to_dict() == other.to_dict()
        if isinstance(other, Mapping):
            return self.to_dict() == dict(other)
        return NotImplemented

    __hash__ = object.__hash__  # type: ignore[assignment]

    def __repr__(self) -> str:
        return (
            f"Envelope(type={self.type!r}, session_id={self.session_id!r}, "
            f"turn_id={self.turn_id!r}, payload={self.payload!r})"
        )

    @classmethod
    def from_dict(cls, value: Any) -> "Envelope":
        if isinstance(value, Envelope):
            return value
        if not isinstance(value, Mapping):
            raise EventValidationError("envelope must be a dict")
        type_value = _get(value, "type", "kind", "event")
        if type_value is None:
            raise EventValidationError("envelope requires a 'type'")
        session_id = _get(value, "session_id", "sessionId")
        if session_id is None:
            raise EventValidationError("envelope requires 'session_id'")
        turn_id = _get(value, "turn_id", "turnId")
        if turn_id is None:
            raise EventValidationError("envelope requires 'turn_id'")
        payload = {
            k: v
            for k, v in value.items()
            if k not in ("type", "kind", "event", "session_id", "sessionId", "turn_id", "turnId")
        }
        return cls(str(type_value), session_id, turn_id, payload)


TaggedEnvelope = Envelope
MessageEnvelope = Envelope
SessionEnvelope = Envelope


def make_envelope(
    type: str,
    session_id: str,
    turn_id: Any,
    payload: Mapping[str, Any] | None = None,
    **fields: Any,
) -> Envelope:
    """Build a tagged envelope from explicit tags."""
    return Envelope(type, session_id, turn_id, payload, **fields)


# ---------------------------------------------------------------------------
# Typed browser -> server events
# ---------------------------------------------------------------------------


@dataclass
class ClientEvent:
    """Base of the typed incoming events.  ``session_id``/``turn_id`` are
    the envelope tags (``None`` when the client omitted them)."""

    EVENT_TYPE: ClassVar[str] = ""

    session_id: str | None = None
    turn_id: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.session_id is not None:
            self.session_id = _coerce_id(self.session_id, "session_id")
        if self.turn_id is not None:
            self.turn_id = _coerce_nonnegative_int(self.turn_id, "turn_id")
        if self.extra is None:
            self.extra = {}
        if not isinstance(self.extra, dict):
            raise EventValidationError("event extra fields must be a dict")

    @property
    def type(self) -> str:  # noqa: A003 - wire name
        return self.EVENT_TYPE

    @property
    def kind(self) -> str:
        return self.EVENT_TYPE

    @property
    def event_type(self) -> str:
        return self.EVENT_TYPE

    def _to_dict(self, specific: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = dict(self.extra)
        if self.EVENT_TYPE:
            out["type"] = self.EVENT_TYPE
        if self.session_id is not None:
            out["session_id"] = self.session_id
        if self.turn_id is not None:
            out["turn_id"] = self.turn_id
        for key, value in specific.items():
            if value is not None:
                out[key] = value
        return out

    def to_dict(self) -> dict[str, Any]:
        return self._to_dict({})

    @classmethod
    def from_dict(cls, payload: Any) -> "ClientEvent":
        return parse_event(payload)  # type: ignore[return-value]


IncomingEvent = ClientEvent
BrowserEvent = ClientEvent
LiveEvent = ClientEvent
Event = ClientEvent


@dataclass
class StartEvent(ClientEvent):
    """``start``: open (or re-join/resume) the live class."""

    EVENT_TYPE: ClassVar[str] = "start"

    topic: str | None = None
    language: str | None = None
    lesson_id: str | None = None
    beat_id: str | None = None
    beat_index: int | None = None
    op_index: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.topic = _coerce_optional_str(self.topic, "topic")
        self.language = _coerce_optional_str(self.language, "language")
        if self.lesson_id is not None:
            self.lesson_id = _coerce_id(self.lesson_id, "lesson_id")
        self.beat_id, self.beat_index, self.op_index = _validate_position_fields(
            self.beat_id, self.beat_index, self.op_index
        )

    def to_dict(self) -> dict[str, Any]:
        return self._to_dict(
            {
                "topic": self.topic,
                "language": self.language,
                "lesson_id": self.lesson_id,
                "beat_id": self.beat_id,
                "beat_index": self.beat_index,
                "op_index": self.op_index,
            }
        )


@dataclass
class AudioEvent(ClientEvent):
    """``audio``: one mic chunk (PCM ``data`` as bytes or base64 text),
    optionally signalling speech-start / end-of-speech, or carrying a
    transcript snippet instead of bytes."""

    EVENT_TYPE: ClassVar[str] = "audio"

    data: Any = None
    transcript: str | None = None
    final: bool = False
    end_of_speech: bool = False
    speech_start: bool = False
    seq: int | None = None
    sample_rate: int | None = None
    channels: int | None = None
    format: str | None = None  # noqa: A003 - wire field name
    beat_id: str | None = None
    beat_index: int | None = None
    op_index: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.data, (bytearray, memoryview)):
            self.data = bytes(self.data)
        elif isinstance(self.data, list):
            try:
                self.data = bytes(
                    _coerce_nonnegative_int(v, "audio data byte") for v in self.data
                )
            except (ValueError, TypeError) as exc:
                raise EventValidationError(
                    "audio data list must contain bytes (integers 0-255)"
                ) from exc
        elif self.data is not None and not isinstance(self.data, (bytes, str)):
            raise EventValidationError("audio data must be bytes or a base64 string")
        self.transcript = _coerce_optional_str(self.transcript, "transcript")
        self.final = _coerce_bool(self.final, "final")
        self.end_of_speech = _coerce_bool(self.end_of_speech, "end_of_speech")
        self.speech_start = _coerce_bool(self.speech_start, "speech_start")
        if self.seq is not None:
            self.seq = _coerce_nonnegative_int(self.seq, "seq")
        if self.sample_rate is not None:
            self.sample_rate = _coerce_int(self.sample_rate, "sample_rate", minimum=1)
        if self.channels is not None:
            self.channels = _coerce_int(self.channels, "channels", minimum=1)
        self.format = _coerce_optional_str(self.format, "format")
        self.beat_id, self.beat_index, self.op_index = _validate_position_fields(
            self.beat_id, self.beat_index, self.op_index
        )
        has_data = self.data is not None and len(self.data) > 0  # type: ignore[arg-type]
        announced = self.speech_start or self.end_of_speech or self.final
        if not has_data and not announced and not (self.transcript and self.transcript.strip()):
            raise EventValidationError(
                "audio event requires data (bytes/base64), a transcript, "
                "or a speech_start/end_of_speech flag"
            )

    @property
    def audio_data(self) -> Any:
        return self.data

    @property
    def is_final(self) -> bool:
        return self.final or self.end_of_speech

    @property
    def is_speech_start(self) -> bool:
        return self.speech_start

    def to_dict(self) -> dict[str, Any]:
        return self._to_dict(
            {
                "data": self.data,
                "transcript": self.transcript,
                "final": self.final or None,
                "end_of_speech": self.end_of_speech or None,
                "speech_start": self.speech_start or None,
                "seq": self.seq,
                "sample_rate": self.sample_rate,
                "channels": self.channels,
                "format": self.format,
                "beat_id": self.beat_id,
                "beat_index": self.beat_index,
                "op_index": self.op_index,
            }
        )


# Friendly alias: the wire type is "audio", the thing it carries is a chunk.
AudioChunkEvent = AudioEvent


@dataclass
class ChatEvent(ClientEvent):
    """``chat``: a typed learner message.  ``replying_to_teacher`` marks
    it as the answer to a teacher question (the "Replying to teacher"
    tag); without it, a message during TEACHING is a private tutor chat
    that never interrupts the lesson."""

    EVENT_TYPE: ClassVar[str] = "chat"

    text: str = ""
    replying_to_teacher: bool = False
    beat_id: str | None = None
    beat_index: int | None = None
    op_index: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.text, str) or not self.text.strip():
            raise EventValidationError("chat event requires non-empty 'text'")
        self.replying_to_teacher = _coerce_bool(
            self.replying_to_teacher, "replying_to_teacher"
        )
        self.beat_id, self.beat_index, self.op_index = _validate_position_fields(
            self.beat_id, self.beat_index, self.op_index
        )

    @property
    def message(self) -> str:
        return self.text

    @property
    def content(self) -> str:
        return self.text

    def to_dict(self) -> dict[str, Any]:
        return self._to_dict(
            {
                "text": self.text,
                "replying_to_teacher": self.replying_to_teacher or None,
                "beat_id": self.beat_id,
                "beat_index": self.beat_index,
                "op_index": self.op_index,
            }
        )


ChatMessageEvent = ChatEvent


@dataclass
class PauseEvent(ClientEvent):
    """``pause``: freeze playback at the reported beat/op position."""

    EVENT_TYPE: ClassVar[str] = "pause"

    beat_id: str | None = None
    beat_index: int | None = None
    op_index: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.beat_id, self.beat_index, self.op_index = _validate_position_fields(
            self.beat_id, self.beat_index, self.op_index
        )

    def to_dict(self) -> dict[str, Any]:
        return self._to_dict(
            {"beat_id": self.beat_id, "beat_index": self.beat_index, "op_index": self.op_index}
        )


@dataclass
class ResumeEvent(ClientEvent):
    """``resume``: unpause (companion of ``pause``; a repeat ``start``
    while paused resumes too)."""

    EVENT_TYPE: ClassVar[str] = "resume"

    beat_id: str | None = None
    beat_index: int | None = None
    op_index: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.beat_id, self.beat_index, self.op_index = _validate_position_fields(
            self.beat_id, self.beat_index, self.op_index
        )

    def to_dict(self) -> dict[str, Any]:
        return self._to_dict(
            {"beat_id": self.beat_id, "beat_index": self.beat_index, "op_index": self.op_index}
        )


@dataclass
class BeatDoneEvent(ClientEvent):
    """``beat_done``: the browser finished playing a beat (in RESUMING it
    signals the bridge line finished)."""

    EVENT_TYPE: ClassVar[str] = "beat_done"

    beat_id: str | None = None
    beat_index: int | None = None
    op_index: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.beat_id, self.beat_index, self.op_index = _validate_position_fields(
            self.beat_id, self.beat_index, self.op_index
        )

    def to_dict(self) -> dict[str, Any]:
        return self._to_dict(
            {"beat_id": self.beat_id, "beat_index": self.beat_index, "op_index": self.op_index}
        )


BeatDone = BeatDoneEvent


@dataclass
class InterruptEvent(ClientEvent):
    """``interrupt``: the student started speaking (barge-in).  Carries
    the beat/op position where audio+drawing stopped, so the beat can
    replay after the answer."""

    EVENT_TYPE: ClassVar[str] = "interrupt"

    beat_id: str | None = None
    beat_index: int | None = None
    op_index: int | None = None
    reason: str | None = None
    transcript: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.beat_id, self.beat_index, self.op_index = _validate_position_fields(
            self.beat_id, self.beat_index, self.op_index
        )
        self.reason = _coerce_optional_str(self.reason, "reason")
        self.transcript = _coerce_optional_str(self.transcript, "transcript")

    def to_dict(self) -> dict[str, Any]:
        return self._to_dict(
            {
                "beat_id": self.beat_id,
                "beat_index": self.beat_index,
                "op_index": self.op_index,
                "reason": self.reason,
                "transcript": self.transcript,
            }
        )


_EVENT_TYPES: dict[str, type[ClientEvent]] = {
    "start": StartEvent,
    "audio": AudioEvent,
    "chat": ChatEvent,
    "pause": PauseEvent,
    "resume": ResumeEvent,
    "beat_done": BeatDoneEvent,
    "interrupt": InterruptEvent,
}

_TYPE_ALIASES = {
    "start_session": "start",
    "session_start": "start",
    "speech": "audio",
    "audio_chunk": "audio",
    "message": "chat",
    "text": "chat",
    "beat-done": "beat_done",
    "beat_complete": "beat_done",
    "beat_finished": "beat_done",
    "barge_in": "interrupt",
    "speech_start": "interrupt",
    "stop": "pause",
}


def parse_event(payload: Any) -> ClientEvent:
    """Parse + validate a browser->server message into a typed event.

    Accepts a dict (``type``/``kind``/``event`` key, snake_case with the
    common camelCase aliases tolerated), an :class:`Envelope`, or an
    already-typed event (returned unchanged).  Unknown fields are kept in
    ``event.extra``; unknown types and bad field values raise
    :class:`EventValidationError`.
    """
    if isinstance(payload, ClientEvent):
        return payload
    if isinstance(payload, Envelope):
        payload = payload.to_dict()
    if not isinstance(payload, Mapping):
        raise EventValidationError("event must be a dict with a 'type'")

    raw_type = _get(payload, "type", "kind", "event")
    if raw_type is None:
        raise EventValidationError("event requires a 'type'")
    if not isinstance(raw_type, str) or not raw_type.strip():
        raise EventValidationError("event 'type' must be a non-empty string")
    event_type = raw_type.strip().lower().replace("-", "_")
    event_type = _TYPE_ALIASES.get(event_type, event_type)
    cls = _EVENT_TYPES.get(event_type)
    if cls is None:
        raise EventValidationError(
            f"unknown event type {raw_type!r}; expected one of {sorted(CLIENT_EVENT_TYPES)}"
        )

    session_id = _get(payload, "session_id", "sessionId")
    turn_id = _get(payload, "turn_id", "turnId", "turn")
    position = _extract_position(payload)

    consumed = {
        "type", "kind", "event",
        "session_id", "sessionId", "turn_id", "turnId", "turn",
        *_BEAT_ID_KEYS, *_BEAT_INDEX_KEYS, *_OP_INDEX_KEYS,
        "beatId", "beatIndex", "opIndex",
        "position", "beat_position", "progress", "playback",
    }
    extra = {k: copy.deepcopy(v) for k, v in payload.items() if k not in consumed}

    if cls is StartEvent:
        for key in ("topic", "language", "language_code", "lang", "lesson_id", "lessonId", "lesson"):
            extra.pop(key, None)
        return StartEvent(
            session_id=session_id,
            turn_id=turn_id,
            extra=extra,
            topic=_get(payload, "topic"),
            language=_get(payload, "language", "language_code", "lang"),
            lesson_id=_get(payload, "lesson_id", "lessonId", "lesson"),
            beat_id=position.get("beat_id"),
            beat_index=position.get("beat_index"),
            op_index=position.get("op_index"),
        )
    if cls is AudioEvent:
        for key in (
            "data", "audio", "audio_data", "pcm", "chunk", "bytes", "transcript",
            "final", "is_final", "isFinal", "end_of_speech", "endOfSpeech",
            "speech_end", "speech_start", "speechStart", "speech_started",
            "seq", "sequence", "sample_rate", "sampleRate", "channels",
            "format", "mime_type", "mimeType",
        ):
            extra.pop(key, None)
        data = _get(payload, "data", "audio", "audio_data", "pcm", "chunk", "bytes")
        return AudioEvent(
            session_id=session_id,
            turn_id=turn_id,
            extra=extra,
            data=data,
            transcript=_get(payload, "transcript"),
            final=_get(payload, "final", "is_final", "isFinal") or False,
            end_of_speech=_get(payload, "end_of_speech", "endOfSpeech", "speech_end") or False,
            speech_start=_get(payload, "speech_start", "speechStart", "speech_started") or False,
            seq=_get(payload, "seq", "sequence"),
            sample_rate=_get(payload, "sample_rate", "sampleRate"),
            channels=_get(payload, "channels"),
            format=_get(payload, "format", "mime_type", "mimeType"),
            beat_id=position.get("beat_id"),
            beat_index=position.get("beat_index"),
            op_index=position.get("op_index"),
        )
    if cls is ChatEvent:
        for key in (
            "text", "message", "content",
            "replying_to_teacher", "replyingToTeacher", "reply_to_teacher", "reply",
        ):
            extra.pop(key, None)
        return ChatEvent(
            session_id=session_id,
            turn_id=turn_id,
            extra=extra,
            text=_get(payload, "text", "message", "content"),
            replying_to_teacher=_get(
                payload, "replying_to_teacher", "replyingToTeacher", "reply_to_teacher", "reply"
            )
            or False,
            beat_id=position.get("beat_id"),
            beat_index=position.get("beat_index"),
            op_index=position.get("op_index"),
        )
    if cls is InterruptEvent:
        for key in ("reason", "transcript"):
            extra.pop(key, None)
        return InterruptEvent(
            session_id=session_id,
            turn_id=turn_id,
            extra=extra,
            beat_id=position.get("beat_id"),
            beat_index=position.get("beat_index"),
            op_index=position.get("op_index"),
            reason=_get(payload, "reason"),
            transcript=_get(payload, "transcript"),
        )
    # pause / resume / beat_done share the position-only shape.
    return cls(  # type: ignore[call-arg]
        session_id=session_id,
        turn_id=turn_id,
        extra=extra,
        beat_id=position.get("beat_id"),
        beat_index=position.get("beat_index"),
        op_index=position.get("op_index"),
    )


parse_client_event = parse_event
event_from_dict = parse_event


def validate_event(payload: Any, session: Any = None) -> ClientEvent:
    """Parse an event and, when a session is given, check its envelope
    tags against the session (rejecting stale/mismatched tags)."""
    event = parse_event(payload)
    if session is not None:
        session.validate_event_tags(event)
    return event


# ---------------------------------------------------------------------------
# Handle result
# ---------------------------------------------------------------------------


@dataclass
class HandleResult:
    """Outcome of handling one event / transition.  Dict-like view over
    :meth:`to_dict`; ``envelope`` is the tagged ``state`` message to send
    back to the browser, ``outbound`` any extra tagged messages (e.g.
    ``stop_audio`` after an interrupt)."""

    session_id: str = ""
    state: SessionState = SessionState.TEACHING
    previous_state: SessionState = SessionState.TEACHING
    turn_id: int = 0
    event_type: str = ""
    routing: str = ""
    replying_to_teacher: bool = False
    text: str | None = None
    interrupted_position: BeatPosition | None = None
    envelope: Envelope | None = None
    outbound: tuple[Envelope, ...] = ()
    ok: bool = True

    @property
    def new_state(self) -> SessionState:
        return self.state

    @property
    def current_turn_id(self) -> int:
        return self.turn_id

    @property
    def is_private_chat(self) -> bool:
        return self.routing == "private_chat"

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "session_id": self.session_id,
            "type": self.event_type,
            "event_type": self.event_type,
            "previous_state": self.previous_state.value,
            "state": self.state.value,
            "turn_id": self.turn_id,
            "routing": self.routing,
            "replying_to_teacher": self.replying_to_teacher,
            "text": self.text,
            "interrupted_position": (
                self.interrupted_position.to_dict() if self.interrupted_position else None
            ),
            "envelope": self.envelope.to_dict() if self.envelope else None,
            "outbound": [e.to_dict() for e in self.outbound],
        }

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def keys(self):  # type: ignore[override]
        return self.to_dict().keys()

    def items(self):  # type: ignore[override]
        return self.to_dict().items()

    def values(self):  # type: ignore[override]
        return self.to_dict().values()

    def __getitem__(self, key: str) -> Any:
        if key == "envelope":
            return self.envelope
        return self.to_dict()[key]

    def __contains__(self, key: Any) -> bool:
        return key in self.to_dict()

    def __bool__(self) -> bool:
        return self.ok

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, (SessionState, str)):
            wanted = other.value if isinstance(other, SessionState) else other
            return self.state.value == wanted.strip().upper()
        if isinstance(other, Mapping):
            return self.to_dict() == dict(other)
        if isinstance(other, HandleResult):
            return (
                self.session_id == other.session_id
                and self.state == other.state
                and self.turn_id == other.turn_id
                and self.event_type == other.event_type
            )
        return NotImplemented

    __hash__ = object.__hash__  # type: ignore[assignment]


TransitionResult = HandleResult


# ---------------------------------------------------------------------------
# The session state machine
# ---------------------------------------------------------------------------


class LiveSession:
    """One live-class session: floor state, turn counter, beat position.

    >>> s = LiveSession("s1")
    >>> s.state.value
    'TEACHING'
    >>> s.turn_id
    0
    """

    def __init__(
        self,
        session_id: str | None = None,
        *,
        state: Any = None,
        initial_state: Any = None,
        turn_id: Any = 0,
        lesson_id: str | None = None,
        beat_id: str | None = None,
        beat_index: Any = None,
        op_index: Any = 0,
        **kwargs: Any,
    ):
        # Tolerated aliases: id=, current_beat_id=, current_beat_index=,
        # current_op_index=, initial_turn_id=.
        if session_id is None:
            session_id = kwargs.pop("id", None) or kwargs.pop("sid", None)
        else:
            kwargs.pop("id", None)
            kwargs.pop("sid", None)
        if beat_id is None:
            beat_id = kwargs.pop("current_beat_id", None)
        else:
            kwargs.pop("current_beat_id", None)
        if beat_index is None:
            beat_index = kwargs.pop("current_beat_index", None)
        else:
            kwargs.pop("current_beat_index", None)
        if "initial_turn_id" in kwargs:
            turn_id = kwargs.pop("initial_turn_id")
        if "current_op_index" in kwargs:
            op_index = kwargs.pop("current_op_index")
        if kwargs:
            raise TypeError(
                f"LiveSession got unexpected argument(s): {sorted(kwargs)}"
            )

        self._session_id_explicit = session_id is not None
        self._session_id = (
            _coerce_id(session_id, "session_id")
            if session_id is not None
            else uuid.uuid4().hex
        )
        chosen_state = state if state is not None else initial_state
        self._state = _coerce_state(chosen_state) if chosen_state is not None else SessionState.TEACHING
        self._paused_from: SessionState | None = (
            SessionState.TEACHING if self._state is SessionState.PAUSED else None
        )
        self._turn_id = _coerce_nonnegative_int(turn_id, "turn_id")

        clean_beat_id, clean_index, clean_op = _validate_position_fields(
            beat_id, beat_index, op_index
        )
        self._beat_id = clean_beat_id
        self._beat_index = clean_index
        self._op_index = 0 if clean_op is None else clean_op

        self.lesson_id = (
            _coerce_id(lesson_id, "lesson_id") if lesson_id is not None else None
        )
        self.started = False
        self._interrupted_position: BeatPosition | None = None
        self._paused_position: BeatPosition | None = None
        self._pending_question: str | None = None
        self._last_transcript: str | None = None
        self._interim_transcript: str | None = None
        self._last_chat_text: str | None = None
        self._last_completed_beat_id: str | None = None
        self._last_completed_beat_index: int | None = None
        self._interrupt_reason: str | None = None
        self.audio_chunk_count = 0
        self.audio_byte_count = 0
        self.last_audio_seq: int | None = None
        self.chats: list[dict[str, Any]] = []
        self.events: list[ClientEvent] = []
        self.history: list[dict[str, Any]] = []

    # -- identity / state properties --------------------------------------
    @property
    def session_id(self) -> str:
        return self._session_id

    @session_id.setter
    def session_id(self, value: Any) -> None:
        self._session_id = _coerce_id(value, "session_id")
        self._session_id_explicit = True

    @property
    def id(self) -> str:  # noqa: A003 - alias for session_id
        return self._session_id

    @id.setter
    def id(self, value: Any) -> None:
        self.session_id = value

    @property
    def state(self) -> SessionState:
        return self._state

    @state.setter
    def state(self, value: Any) -> None:
        new_state = _coerce_state(value)
        if new_state is SessionState.PAUSED and self._state is not SessionState.PAUSED:
            self._paused_from = self._state
        if self._state is SessionState.PAUSED and new_state is not SessionState.PAUSED:
            self._paused_from = None
        self._state = new_state

    @property
    def current_state(self) -> SessionState:
        return self._state

    @current_state.setter
    def current_state(self, value: Any) -> None:
        self.state = value

    @property
    def turn_id(self) -> int:
        return self._turn_id

    @turn_id.setter
    def turn_id(self, value: Any) -> None:
        self._turn_id = _coerce_nonnegative_int(value, "turn_id")

    @property
    def current_turn_id(self) -> int:
        return self._turn_id

    @current_turn_id.setter
    def current_turn_id(self, value: Any) -> None:
        self.turn_id = value

    @property
    def turn(self) -> int:
        return self._turn_id

    @property
    def paused(self) -> bool:
        return self._state is SessionState.PAUSED

    @property
    def is_paused(self) -> bool:
        return self.paused

    @property
    def paused_from(self) -> SessionState | None:
        return self._paused_from

    @property
    def previous_state(self) -> SessionState | None:
        return self._paused_from if self.paused else None

    @property
    def state_before_pause(self) -> SessionState | None:
        return self._paused_from

    # -- beat / op position properties --------------------------------------
    @property
    def beat_id(self) -> str | None:
        return self._beat_id

    @beat_id.setter
    def beat_id(self, value: Any) -> None:
        self._beat_id = None if value is None else _coerce_id(value, "beat_id")

    @property
    def current_beat_id(self) -> str | None:
        return self._beat_id

    @current_beat_id.setter
    def current_beat_id(self, value: Any) -> None:
        self.beat_id = value

    @property
    def beat_index(self) -> int | None:
        return self._beat_index

    @beat_index.setter
    def beat_index(self, value: Any) -> None:
        self._beat_index = (
            None if value is None else _coerce_nonnegative_int(value, "beat_index")
        )

    @property
    def current_beat_index(self) -> int | None:
        return self._beat_index

    @current_beat_index.setter
    def current_beat_index(self, value: Any) -> None:
        self.beat_index = value

    @property
    def op_index(self) -> int:
        return self._op_index

    @op_index.setter
    def op_index(self, value: Any) -> None:
        self._op_index = _coerce_nonnegative_int(value, "op_index")

    @property
    def current_op_index(self) -> int:
        return self._op_index

    @current_op_index.setter
    def current_op_index(self, value: Any) -> None:
        self.op_index = value

    @property
    def op_position(self) -> int:
        return self._op_index

    @property
    def position(self) -> BeatPosition:
        """Current playback position as a :class:`BeatPosition`."""
        return BeatPosition(self._beat_id, self._beat_index, self._op_index)

    @property
    def beat_position(self) -> BeatPosition:
        return self.position

    @property
    def current_position(self) -> BeatPosition:
        return self.position

    @property
    def interrupted_position(self) -> BeatPosition | None:
        """Beat/op position saved when the student last barged in."""
        return self._interrupted_position

    @property
    def saved_position(self) -> BeatPosition | None:
        return self._interrupted_position

    @property
    def interrupt_position(self) -> BeatPosition | None:
        return self._interrupted_position

    @property
    def paused_position(self) -> BeatPosition | None:
        return self._paused_position

    @property
    def pending_question(self) -> str | None:
        return self._pending_question

    @property
    def waiting_question(self) -> str | None:
        return self._pending_question

    @property
    def last_transcript(self) -> str | None:
        return self._last_transcript

    @property
    def transcript(self) -> str | None:
        return self._last_transcript

    @property
    def interim_transcript(self) -> str | None:
        return self._interim_transcript

    @property
    def last_chat_text(self) -> str | None:
        return self._last_chat_text

    @property
    def transitions(self) -> list[dict[str, Any]]:
        return list(self.history)

    def __repr__(self) -> str:
        return (
            f"LiveSession(session_id={self._session_id!r}, "
            f"state={self._state.value!r}, turn_id={self._turn_id!r}, "
            f"beat_id={self._beat_id!r}, beat_index={self._beat_index!r}, "
            f"op_index={self._op_index!r})"
        )

    # -- turn helpers --------------------------------------------------------
    def next_turn(self) -> int:
        """Mint the next turn id (monotonically increasing)."""
        self._turn_id += 1
        return self._turn_id

    bump_turn = next_turn
    new_turn = next_turn

    def is_current_turn(self, turn_id: Any) -> bool:
        if turn_id is None:
            return False
        try:
            return _coerce_nonnegative_int(turn_id, "turn_id") == self._turn_id
        except EventValidationError:
            return False

    def is_stale_turn(self, turn_id: Any) -> bool:
        if turn_id is None:
            return False
        try:
            return _coerce_nonnegative_int(turn_id, "turn_id") < self._turn_id
        except EventValidationError:
            return False

    def check_turn(self, turn_id: Any) -> int:
        """Raise unless ``turn_id`` is exactly the current turn."""
        if turn_id is None:
            raise EventValidationError("turn_id is required")
        value = _coerce_nonnegative_int(turn_id, "turn_id")
        if value < self._turn_id:
            raise StaleTurnError(
                f"stale turn_id {value}; current turn is {self._turn_id} "
                "(message belongs to an interrupted turn)"
            )
        if value > self._turn_id:
            raise FutureTurnError(
                f"turn_id {value} is ahead of current turn {self._turn_id}"
            )
        return value

    validate_turn = check_turn

    # -- envelope tagging / validation ---------------------------------------
    def make_envelope(
        self,
        type: str,
        payload: Mapping[str, Any] | None = None,
        *,
        turn_id: Any = None,
        **fields: Any,
    ) -> Envelope:
        """Tag an outgoing message with this session's id + current turn.

        Passing an explicit ``turn_id`` other than the current one raises
        (a stale tag must never be stamped onto a fresh message; build a
        raw :class:`Envelope` directly if you need one for a negative
        test)."""
        if turn_id is not None:
            coerced = _coerce_nonnegative_int(turn_id, "turn_id")
            if coerced != self._turn_id:
                if coerced < self._turn_id:
                    raise StaleTurnError(
                        f"cannot tag envelope with stale turn_id {coerced}; "
                        f"current turn is {self._turn_id}"
                    )
                raise FutureTurnError(
                    f"cannot tag envelope with future turn_id {coerced}; "
                    f"current turn is {self._turn_id}"
                )
        return Envelope(type, self._session_id, self._turn_id, payload, **fields)

    envelope = make_envelope
    tag = make_envelope

    def tag_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Copy a payload dict with this session's tags filled in."""
        merged = dict(payload)
        merged.setdefault("session_id", self._session_id)
        merged.setdefault("turn_id", self._turn_id)
        if merged["session_id"] != self._session_id:
            raise SessionMismatchError(
                f"session_id {merged['session_id']!r} does not match {self._session_id!r}"
            )
        coerced = _coerce_nonnegative_int(merged["turn_id"], "turn_id")
        if coerced != self._turn_id:
            raise StaleTurnError(
                f"turn_id {coerced} does not match current turn {self._turn_id}"
            )
        return merged

    def state_envelope(self, **fields: Any) -> Envelope:
        payload: dict[str, Any] = {
            "state": self._state.value,
            "paused": self.paused,
            "paused_from": self._paused_from.value if self._paused_from else None,
            "beat_id": self._beat_id,
            "beat_index": self._beat_index,
            "op_index": self._op_index,
            "interrupted_position": (
                self._interrupted_position.to_dict() if self._interrupted_position else None
            ),
            "pending_question": self._pending_question,
        }
        payload.update(fields)
        return self.make_envelope("state", payload)

    def stop_audio_envelope(self, reason: str | None = None) -> Envelope:
        return self.make_envelope("stop_audio", {"reason": reason})

    def error_envelope(self, message: str, code: str | None = None) -> Envelope:
        return self.make_envelope(
            "error", {"message": str(message), "code": code, "error": str(message)}
        )

    def validate_envelope(self, value: Any) -> Envelope:
        """Validate tags on an envelope/dict/event against this session."""
        if isinstance(value, ClientEvent):
            env = Envelope(value.EVENT_TYPE, value.session_id or "", value.turn_id)
            if not value.session_id:
                raise EventValidationError("envelope requires 'session_id'")
            if value.turn_id is None:
                raise EventValidationError("envelope requires 'turn_id'")
        else:
            env = Envelope.from_dict(value)
        if env.session_id != self._session_id:
            raise SessionMismatchError(
                f"session_id {env.session_id!r} does not match {self._session_id!r}"
            )
        self.check_turn(env.turn_id)
        return env

    validate_outgoing = validate_envelope

    def is_current_envelope(self, value: Any) -> bool:
        try:
            self.validate_envelope(value)
            return True
        except (EventValidationError, SessionError):
            return False

    def validate_event_tags(self, event: ClientEvent) -> ClientEvent:
        """Check an incoming event's tags (see module docstring rules)."""
        self._check_tags(event)
        return event

    def _check_tags(self, event: ClientEvent) -> None:
        if event.session_id is not None:
            if not self.started and not self._session_id_explicit and self._turn_id == 0:
                # First message into an auto-id session establishes the id.
                self._session_id = event.session_id
            elif event.session_id != self._session_id:
                raise SessionMismatchError(
                    f"session_id {event.session_id!r} does not match {self._session_id!r}"
                )
        if event.turn_id is None or isinstance(event, StartEvent):
            return
        if not self.started and self._turn_id == 0:
            # Lenient first contact: adopt a client-supplied baseline turn.
            self._turn_id = event.turn_id
            return
        if self._turn_id > 0:
            self.check_turn(event.turn_id)

    # -- snapshots -------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self._session_id,
            "state": self._state.value,
            "turn_id": self._turn_id,
            "started": self.started,
            "paused": self.paused,
            "paused_from": self._paused_from.value if self._paused_from else None,
            "lesson_id": self.lesson_id,
            "beat_id": self._beat_id,
            "current_beat_id": self._beat_id,
            "beat_index": self._beat_index,
            "current_beat_index": self._beat_index,
            "op_index": self._op_index,
            "current_op_index": self._op_index,
            "position": self.position.to_dict(),
            "interrupted_position": (
                self._interrupted_position.to_dict() if self._interrupted_position else None
            ),
            "paused_position": (
                self._paused_position.to_dict() if self._paused_position else None
            ),
            "pending_question": self._pending_question,
            "last_transcript": self._last_transcript,
            "last_chat_text": self._last_chat_text,
            "audio_chunk_count": self.audio_chunk_count,
            "audio_byte_count": self.audio_byte_count,
            "last_audio_seq": self.last_audio_seq,
        }

    to_dict = snapshot
    state_dict = snapshot

    @classmethod
    def from_snapshot(cls, value: Mapping[str, Any]) -> "LiveSession":
        if not isinstance(value, Mapping):
            raise EventValidationError("snapshot must be a dict")
        session = cls(
            _get(value, "session_id", "sessionId"),
            state=_get(value, "state"),
            turn_id=_get(value, "turn_id", "turnId") or 0,
            lesson_id=_get(value, "lesson_id", "lessonId", "lesson"),
            beat_id=_get(value, "beat_id", "current_beat_id"),
            beat_index=_get(value, "beat_index", "current_beat_index"),
            op_index=_get(value, "op_index", "current_op_index") or 0,
        )
        session.started = bool(value.get("started", False))
        paused_from = value.get("paused_from")
        if paused_from is not None:
            session._paused_from = _coerce_state(paused_from)
        elif session._state is SessionState.PAUSED:
            session._paused_from = SessionState.TEACHING
        interrupted = value.get("interrupted_position")
        if interrupted is not None:
            session._interrupted_position = BeatPosition.from_dict(interrupted)
        paused_pos = value.get("paused_position")
        if paused_pos is not None:
            session._paused_position = BeatPosition.from_dict(paused_pos)
        session._pending_question = _coerce_optional_str(
            value.get("pending_question"), "pending_question"
        )
        session._last_transcript = _coerce_optional_str(
            value.get("last_transcript"), "last_transcript"
        )
        return session

    # -- position tracking -------------------------------------------------------
    def _apply_position(
        self,
        beat_id: Any = None,
        beat_index: Any = None,
        op_index: Any = None,
        position: Any = None,
    ) -> BeatPosition:
        if position is not None:
            pos = BeatPosition.from_dict(position)
            if beat_id is None:
                beat_id = pos.beat_id
            if beat_index is None:
                beat_index = pos.beat_index
            if op_index is None:
                op_index = pos.op_index
        clean_beat_id, clean_index, clean_op = _validate_position_fields(
            beat_id, beat_index, op_index
        )
        if clean_beat_id is not None:
            self._beat_id = clean_beat_id
        if clean_index is not None:
            self._beat_index = clean_index
        if clean_op is not None:
            self._op_index = clean_op
        return self.position

    def set_current_beat(
        self,
        beat_id: Any = None,
        beat_index: Any = None,
        op_index: Any = 0,
        *,
        position: Any = None,
    ) -> BeatPosition:
        """Point the session at the beat now playing (server-side hook:
        called when a ``beat`` envelope is sent to the browser)."""
        if position is not None:
            pos = BeatPosition.from_dict(position)
            beat_id = pos.beat_id if beat_id is None else beat_id
            beat_index = pos.beat_index if beat_index is None else beat_index
            op_index = pos.op_index
        clean_beat_id, clean_index, clean_op = _validate_position_fields(
            beat_id, beat_index, op_index
        )
        self._beat_id = clean_beat_id
        self._beat_index = clean_index
        self._op_index = 0 if clean_op is None else clean_op
        return self.position

    start_beat = set_current_beat
    play_beat = set_current_beat
    set_beat = set_current_beat

    def record_op_progress(self, op_index: Any, beat_id: Any = None, beat_index: Any = None) -> BeatPosition:
        """Browser drawing progress within the current beat."""
        return self._apply_position(beat_id, beat_index, op_index)

    update_op = record_op_progress
    record_progress = record_op_progress
    update_position = record_op_progress

    def _snapshot_interrupted(self, ev: Any = None) -> BeatPosition:
        self._apply_position(
            getattr(ev, "beat_id", None),
            getattr(ev, "beat_index", None),
            getattr(ev, "op_index", None),
        )
        self._interrupted_position = self.position
        return self._interrupted_position

    def _restore_interrupted(self) -> None:
        if self._interrupted_position is not None:
            self._beat_id = self._interrupted_position.beat_id
            self._beat_index = self._interrupted_position.beat_index
            self._op_index = self._interrupted_position.op_index

    def _advance_after_beat(self, done_beat_id: Any, done_beat_index: Any) -> None:
        previous_id = self._beat_id
        completed_id = done_beat_id if done_beat_id is not None else previous_id
        completed_index = done_beat_index if done_beat_index is not None else self._beat_index
        self._last_completed_beat_id = completed_id
        self._last_completed_beat_index = completed_index
        # Advance the pointer unless the server already moved to a later beat.
        if completed_index is not None and (
            self._beat_index is None or self._beat_index <= completed_index
        ):
            self._beat_index = completed_index + 1
        if (
            self._beat_id is not None
            and completed_id is not None
            and self._beat_id == completed_id
        ):
            self._beat_id = None
        self._op_index = 0
        saved = self._interrupted_position
        if saved is not None:
            id_matches = saved.beat_id is None or completed_id is None or saved.beat_id == completed_id
            index_matches = (
                saved.beat_index is None
                or completed_index is None
                or saved.beat_index == completed_index
            )
            if id_matches and index_matches:
                self._interrupted_position = None

    # -- generic transitions -------------------------------------------------------
    def can_transition(self, to_state: Any) -> bool:
        target = _coerce_state(to_state)
        if target is self._state:
            return True
        return target in TRANSITIONS[self._state]

    def transition(self, to_state: Any, *, force: bool = False) -> HandleResult:
        """Move to ``to_state`` if the graph allows it (with the usual
        floor-change side effects: snapshot on LISTENING, restore on
        TEACHING-from-RESUMING, turn bumps).  Prefer the named methods /
        events; this is the escape hatch."""
        target = _coerce_state(to_state)
        previous = self._state
        if target is previous:
            return self._make_result("transition", previous, "noop")
        if not force and target not in TRANSITIONS[previous]:
            raise InvalidTransitionError(
                f"cannot transition {previous.value} -> {target.value}"
            )
        bumped = False
        if target is SessionState.PAUSED:
            self._paused_from = previous
            self._paused_position = self.position
            self.next_turn()
            bumped = True
        elif previous is SessionState.PAUSED:
            self._paused_from = None
            self.next_turn()
            bumped = True
        if target is SessionState.LISTENING:
            self._snapshot_interrupted()
            if not bumped:
                self.next_turn()
        elif target is SessionState.ANSWERING:
            if not bumped:
                self.next_turn()
            self._pending_question = None
        elif target is SessionState.TEACHING and previous is SessionState.RESUMING:
            self._restore_interrupted()
            self.next_turn()
        self._state = target
        return self._make_result("transition", previous, "transition")

    # -- event handling -------------------------------------------------------------
    def handle_event(self, event: Any, payload: Any = None) -> HandleResult:
        """Validate and apply one browser->server event; returns the
        outcome including the tagged ``state`` envelope to send back.
        Also accepts ``handle_event("chat", {"text": ...})``."""
        if isinstance(event, str):
            if payload is None:
                event = {"type": event}
            elif isinstance(payload, Mapping):
                event = {"type": event, **dict(payload)}
            else:
                raise EventValidationError("payload must be a dict when type is given")
        elif payload is not None:
            raise EventValidationError("payload is only accepted with an event type string")
        ev = parse_event(event)
        self._check_tags(ev)
        previous = self._state
        routing, replying, text, outbound = self._dispatch(ev, previous)
        return self._make_result(
            ev.EVENT_TYPE,
            previous,
            routing,
            replying=replying,
            text=text,
            outbound=outbound,
            event=ev,
        )

    # Aliases (the route layer may use any of these names).
    handle = handle_event
    apply = handle_event
    dispatch = handle_event
    process = handle_event
    receive = handle_event
    on_event = handle_event

    def _ensure_started(self) -> None:
        if not self.started:
            self.started = True
            if self._turn_id == 0:
                self._turn_id = 1

    def _dispatch(
        self, ev: ClientEvent, previous: SessionState
    ) -> tuple[str, bool, str | None, list[Envelope]]:
        if isinstance(ev, StartEvent):
            return self._handle_start(ev)
        self._ensure_started()
        if isinstance(ev, InterruptEvent):
            return self._handle_interrupt(ev)
        if isinstance(ev, AudioEvent):
            return self._handle_audio(ev)
        if isinstance(ev, ChatEvent):
            return self._handle_chat(ev)
        if isinstance(ev, PauseEvent):
            return self._handle_pause(ev)
        if isinstance(ev, ResumeEvent):
            return self._handle_resume(ev)
        if isinstance(ev, BeatDoneEvent):
            return self._handle_beat_done(ev)
        raise EventValidationError(f"unsupported event {ev!r}")  # pragma: no cover

    def _handle_start(self, ev: StartEvent) -> tuple[str, bool, str | None, list[Envelope]]:
        was_started = self.started
        self._ensure_started()
        if ev.lesson_id is not None:
            self.lesson_id = ev.lesson_id
        self._apply_position(ev.beat_id, ev.beat_index, ev.op_index)
        if not was_started:
            self._state = SessionState.TEACHING
            return "started", False, None, []
        if self._state is SessionState.PAUSED:
            target = self._paused_from or SessionState.TEACHING
            self._state = target
            self._paused_from = None
            self.next_turn()
            return "resumed", False, None, []
        return "started", False, None, []

    def _enter_listening(self, ev: Any, *, snapshot: bool = True) -> list[Envelope]:
        if snapshot:
            self._snapshot_interrupted(ev)
        self._state = SessionState.LISTENING
        self.next_turn()
        return [self.stop_audio_envelope("interrupt")]

    def _handle_interrupt(self, ev: InterruptEvent) -> tuple[str, bool, str | None, list[Envelope]]:
        if self._state is SessionState.PAUSED:
            raise InvalidTransitionError(
                "cannot interrupt while PAUSED; send resume (or start) first"
            )
        if ev.transcript and ev.transcript.strip():
            self._interim_transcript = ev.transcript
        self._interrupt_reason = ev.reason
        if self._state is SessionState.LISTENING:
            # Duplicate speech-start: keep the original snapshot, only
            # refresh fields the client explicitly reported.
            self._apply_position(ev.beat_id, ev.beat_index, ev.op_index)
            if self._interrupted_position is not None:
                merged = self._interrupted_position
                self._interrupted_position = BeatPosition(
                    ev.beat_id if ev.beat_id is not None else merged.beat_id,
                    ev.beat_index if ev.beat_index is not None else merged.beat_index,
                    ev.op_index if ev.op_index is not None else merged.op_index,
                )
            return "listening", False, ev.transcript, []
        outbound = self._enter_listening(ev)
        return "listening", False, ev.transcript, outbound

    def _handle_audio(self, ev: AudioEvent) -> tuple[str, bool, str | None, list[Envelope]]:
        if self._state is SessionState.PAUSED:
            raise InvalidTransitionError("audio received while PAUSED; resume first")
        if ev.data is not None:
            self.audio_chunk_count += 1
            self.audio_byte_count += _audio_length(ev.data)
        if ev.seq is not None:
            self.last_audio_seq = ev.seq if self.last_audio_seq is None else max(self.last_audio_seq, ev.seq)
        end_of_speech = bool(ev.final or ev.end_of_speech)
        transcript = ev.transcript.strip() if ev.transcript else None

        if self._state is SessionState.LISTENING:
            if transcript:
                self._interim_transcript = transcript
            if end_of_speech:
                return self._begin_answering_locked(transcript or self._interim_transcript)
            return "audio_buffered", False, transcript or self._interim_transcript, []

        # Any other floor state: mic audio means the student is speaking.
        if end_of_speech:
            # One-shot utterance (start+final in a single message).
            previous_state = self._state
            was_teaching = previous_state is SessionState.TEACHING
            if previous_state in (SessionState.TEACHING, SessionState.RESUMING):
                self._snapshot_interrupted(ev)
            self._state = SessionState.ANSWERING
            self.next_turn()
            self._pending_question = None
            final_text = transcript or self._interim_transcript
            self._last_transcript = final_text
            self._interim_transcript = None
            outbound = [self.stop_audio_envelope("interrupt")] if was_teaching else []
            return "answer", not was_teaching, final_text, outbound

        if transcript:
            self._interim_transcript = transcript
        outbound = self._enter_listening(ev)
        routing = "speech_start" if ev.speech_start else "listening"
        return routing, False, transcript, outbound

    def _begin_answering_locked(
        self, transcript: str | None
    ) -> tuple[str, bool, str | None, list[Envelope]]:
        self._state = SessionState.ANSWERING
        self.next_turn()
        self._pending_question = None
        self._last_transcript = transcript
        self._interim_transcript = None
        return "answer", True, transcript, []

    def _handle_chat(self, ev: ChatEvent) -> tuple[str, bool, str | None, list[Envelope]]:
        text = ev.text
        self._last_chat_text = text
        self.chats.append(
            {
                "text": text,
                "replying_to_teacher": bool(ev.replying_to_teacher),
                "state": self._state.value,
                "turn_id": self._turn_id,
            }
        )
        if len(self.chats) > 200:
            del self.chats[:-200]
        explicit = bool(ev.replying_to_teacher)
        if self._state is SessionState.WAITING:
            return self._begin_answering_locked(text)
        if self._state is SessionState.LISTENING:
            return self._begin_answering_locked(text)
        if self._state is SessionState.TEACHING and explicit:
            self._snapshot_interrupted(ev)
            return self._begin_answering_locked(text)
        if self._state is SessionState.TEACHING:
            # Private tutor chat: the lesson keeps playing untouched.
            return "private_chat", False, text, []
        # ANSWERING / RESUMING / PAUSED: record now, answer later.
        return "queued_chat", explicit, text, []

    def _handle_pause(self, ev: PauseEvent) -> tuple[str, bool, str | None, list[Envelope]]:
        self._apply_position(ev.beat_id, ev.beat_index, ev.op_index)
        if self._state is SessionState.PAUSED:
            return "paused", False, None, []
        self._paused_from = self._state
        self._paused_position = self.position
        self._state = SessionState.PAUSED
        self.next_turn()
        return "paused", False, None, [self.stop_audio_envelope("pause")]

    def _handle_resume(self, ev: ResumeEvent) -> tuple[str, bool, str | None, list[Envelope]]:
        self._apply_position(ev.beat_id, ev.beat_index, ev.op_index)
        if self._state is not SessionState.PAUSED:
            return "resumed", False, None, []
        target = self._paused_from or SessionState.TEACHING
        self._state = target
        self._paused_from = None
        self._paused_position = None
        self.next_turn()
        return "resumed", False, None, []

    def _handle_beat_done(self, ev: BeatDoneEvent) -> tuple[str, bool, str | None, list[Envelope]]:
        if self._state is SessionState.TEACHING:
            self._advance_after_beat(ev.beat_id, ev.beat_index)
            return "beat_done", False, None, []
        if self._state is SessionState.WAITING:
            # Late completion for the question beat the teacher just asked.
            self._advance_after_beat(ev.beat_id, ev.beat_index)
            return "beat_done", False, None, []
        if self._state is SessionState.RESUMING:
            # Bridge line finished: replay the interrupted beat.
            self._restore_interrupted()
            self._state = SessionState.TEACHING
            self.next_turn()
            return "resumed_teaching", False, None, []
        raise InvalidTransitionError(
            f"beat_done is not valid while {self._state.value} "
            "(only TEACHING / WAITING / RESUMING complete beats)"
        )

    # -- result plumbing ---------------------------------------------------------
    def _make_result(
        self,
        event_type: str,
        previous_state: SessionState,
        routing: str,
        *,
        replying: bool = False,
        text: str | None = None,
        outbound: list[Envelope] | tuple[Envelope, ...] = (),
        event: ClientEvent | None = None,
    ) -> HandleResult:
        envelope = self.state_envelope(
            event_type=event_type,
            previous_state=previous_state.value,
            routing=routing,
            replying_to_teacher=bool(replying),
            text=text,
        )
        all_outbound = tuple(outbound) + (envelope,)
        self.history.append(
            {
                "event_type": event_type,
                "from_state": previous_state.value,
                "to_state": self._state.value,
                "turn_id": self._turn_id,
                "routing": routing,
            }
        )
        if len(self.history) > 500:
            del self.history[:-500]
        if event is not None and not isinstance(event, AudioEvent):
            self.events.append(event)
            if len(self.events) > 200:
                del self.events[:-200]
        return HandleResult(
            session_id=self._session_id,
            state=self._state,
            previous_state=previous_state,
            turn_id=self._turn_id,
            event_type=event_type,
            routing=routing,
            replying_to_teacher=bool(replying),
            text=text,
            interrupted_position=self._interrupted_position,
            envelope=envelope,
            outbound=all_outbound,
        )

    # -- named transitions (server-side orchestration) ------------------------------
    def start(
        self,
        *,
        lesson_id: Any = None,
        beat_id: Any = None,
        beat_index: Any = None,
        op_index: Any = None,
        position: Any = None,
        **kwargs: Any,
    ) -> HandleResult:
        """Open the class (or resume from PAUSED on a repeat start)."""
        if position is not None:
            pos = BeatPosition.from_dict(position)
            beat_id = pos.beat_id if beat_id is None else beat_id
            beat_index = pos.beat_index if beat_index is None else beat_index
            op_index = pos.op_index if op_index is None else op_index
        topic = kwargs.pop("topic", None)
        language = kwargs.pop("language", None)
        if kwargs:
            raise TypeError(f"start() got unexpected argument(s): {sorted(kwargs)}")
        return self.handle_event(
            StartEvent(
                session_id=self._session_id,
                lesson_id=_coerce_id(lesson_id, "lesson_id") if lesson_id is not None else None,
                beat_id=beat_id,
                beat_index=beat_index,
                op_index=op_index,
                topic=_coerce_optional_str(topic, "topic"),
                language=_coerce_optional_str(language, "language"),
            )
        )

    def interrupt(
        self,
        beat_id: Any = None,
        beat_index: Any = None,
        op_index: Any = None,
        *,
        position: Any = None,
        reason: str | None = None,
        transcript: str | None = None,
        **kwargs: Any,
    ) -> HandleResult:
        """Student barged in: save beat/op position, drop to LISTENING,
        bump the turn (teacher audio from the old turn is now stale)."""
        if "beat" in kwargs and beat_id is None:
            beat_id = kwargs.pop("beat")
        if kwargs:
            raise TypeError(f"interrupt() got unexpected argument(s): {sorted(kwargs)}")
        if position is not None:
            pos = BeatPosition.from_dict(position)
            beat_id = pos.beat_id if beat_id is None else beat_id
            beat_index = pos.beat_index if beat_index is None else beat_index
            op_index = pos.op_index if op_index is None else op_index
        return self.handle_event(
            InterruptEvent(
                session_id=self._session_id,
                turn_id=self._turn_id if self.started else None,
                beat_id=beat_id,
                beat_index=beat_index,
                op_index=op_index,
                reason=reason,
                transcript=transcript,
            )
        )

    def on_speech_start(self, **kwargs: Any) -> HandleResult:
        kwargs.setdefault("reason", "speech_start")
        return self.interrupt(**kwargs)

    speech_start = on_speech_start
    begin_listening = on_speech_start
    barge_in = on_speech_start

    def begin_answering(
        self, transcript: str | None = None, *, text: str | None = None
    ) -> HandleResult:
        """End of speech: LISTENING (or WAITING) -> ANSWERING, new turn."""
        final_text = transcript if transcript is not None else text
        self._ensure_started()
        previous = self._state
        if previous not in (SessionState.LISTENING, SessionState.WAITING):
            raise InvalidTransitionError(
                f"cannot begin answering from {previous.value}; "
                "expected LISTENING or WAITING"
            )
        chosen = final_text if final_text is not None else self._interim_transcript
        self._begin_answering_locked(chosen)
        return self._make_result("speech_end", previous, "answer", replying=True, text=chosen)

    end_speech = begin_answering
    on_speech_end = begin_answering
    speech_end = begin_answering
    finish_speech = begin_answering

    def finish_answering(self) -> HandleResult:
        """Answer spoken: ANSWERING -> RESUMING (bridge line next)."""
        self._ensure_started()
        previous = self._state
        if previous is not SessionState.ANSWERING:
            raise InvalidTransitionError(
                f"cannot finish answering from {previous.value}; expected ANSWERING"
            )
        self._state = SessionState.RESUMING
        return self._make_result("answer_done", previous, "resuming", text=self._last_transcript)

    answer_done = finish_answering
    begin_resuming = finish_answering

    def finish_resuming(self) -> HandleResult:
        """Bridge line spoken: RESUMING -> TEACHING, interrupted beat
        position restored for replay, new turn."""
        self._ensure_started()
        previous = self._state
        if previous is not SessionState.RESUMING:
            raise InvalidTransitionError(
                f"cannot finish resuming from {previous.value}; expected RESUMING"
            )
        self._restore_interrupted()
        self._state = SessionState.TEACHING
        self.next_turn()
        return self._make_result("bridge_done", previous, "resumed_teaching")

    resume_teaching = finish_resuming
    bridge_done = finish_resuming
    complete_resuming = finish_resuming

    def ask_question(
        self,
        question: str | None = None,
        *,
        text: str | None = None,
        beat_id: Any = None,
        beat_index: Any = None,
        op_index: Any = None,
    ) -> HandleResult:
        """Teacher asked the class: TEACHING -> WAITING.  The next voice
        utterance or chat message is the answer."""
        self._ensure_started()
        previous = self._state
        chosen = question if question is not None else text
        if previous is SessionState.WAITING:
            if chosen is not None:
                self._pending_question = _coerce_optional_str(chosen, "question")
            return self._make_result("ask", previous, "waiting", text=self._pending_question)
        if previous is not SessionState.TEACHING:
            raise InvalidTransitionError(
                f"teacher can only ask from TEACHING, not {previous.value}"
            )
        self._apply_position(beat_id, beat_index, op_index)
        self._state = SessionState.WAITING
        self._pending_question = _coerce_optional_str(chosen, "question")
        return self._make_result("ask", previous, "waiting", text=self._pending_question)

    begin_waiting = ask_question
    wait_for_answer = ask_question
    teacher_asks = ask_question

    def pause(
        self,
        beat_id: Any = None,
        beat_index: Any = None,
        op_index: Any = None,
        *,
        position: Any = None,
    ) -> HandleResult:
        """Pause playback; position (current or reported) is kept and the
        turn bumps so in-flight audio goes stale."""
        if position is not None:
            pos = BeatPosition.from_dict(position)
            beat_id = pos.beat_id if beat_id is None else beat_id
            beat_index = pos.beat_index if beat_index is None else beat_index
            op_index = pos.op_index if op_index is None else op_index
        self._ensure_started()
        return self.handle_event(
            PauseEvent(
                session_id=self._session_id,
                turn_id=self._turn_id,
                beat_id=beat_id,
                beat_index=beat_index,
                op_index=op_index,
            )
        )

    def resume(
        self,
        beat_id: Any = None,
        beat_index: Any = None,
        op_index: Any = None,
        *,
        position: Any = None,
    ) -> HandleResult:
        """Resume from PAUSED back to the pre-pause state (new turn)."""
        if position is not None:
            pos = BeatPosition.from_dict(position)
            beat_id = pos.beat_id if beat_id is None else beat_id
            beat_index = pos.beat_index if beat_index is None else beat_index
            op_index = pos.op_index if op_index is None else op_index
        self._ensure_started()
        return self.handle_event(
            ResumeEvent(
                session_id=self._session_id,
                turn_id=self._turn_id,
                beat_id=beat_id,
                beat_index=beat_index,
                op_index=op_index,
            )
        )

    def beat_done(
        self, beat_id: Any = None, beat_index: Any = None, *, op_index: Any = None
    ) -> HandleResult:
        """The browser finished a beat (valid in TEACHING/WAITING; in
        RESUMING it completes the bridge and resumes teaching)."""
        self._ensure_started()
        return self.handle_event(
            BeatDoneEvent(
                session_id=self._session_id,
                turn_id=self._turn_id,
                beat_id=beat_id,
                beat_index=beat_index,
                op_index=op_index,
            )
        )

    on_beat_done = beat_done
    complete_beat = beat_done

    def receive_audio(self, data: Any = None, **kwargs: Any) -> HandleResult:
        return self.handle_event(AudioEvent(data=data, **kwargs))

    def receive_chat(self, text: str, *, replying_to_teacher: bool = False) -> HandleResult:
        return self.handle_event(
            ChatEvent(text=text, replying_to_teacher=replying_to_teacher)
        )


Session = LiveSession


def create_session(session_id: str | None = None, **kwargs: Any) -> LiveSession:
    """Factory alias for :class:`LiveSession`."""
    return LiveSession(session_id, **kwargs)


# ---------------------------------------------------------------------------
# Self-check (docstring example, executable without pytest)
# ---------------------------------------------------------------------------


def run_self_check() -> bool:
    """Exercise the whole state machine; returns True, asserts on failure."""

    def raises(error_type: type[BaseException], fn: Any, *args: Any, **kwargs: Any) -> None:
        try:
            fn(*args, **kwargs)
        except error_type:
            return
        raise AssertionError(f"expected {error_type.__name__} from {fn!r}")

    # --- main loop: TEACHING -> LISTENING -> ANSWERING -> RESUMING -> TEACHING
    s = LiveSession(session_id="s1")
    assert s.state is SessionState.TEACHING and s.turn_id == 0
    r = s.handle_event({"type": "start", "beat_id": "l1-b3", "beat_index": 2})
    assert r.state is SessionState.TEACHING and s.turn_id == 1
    assert r.envelope is not None and r.envelope.session_id == "s1" and r.envelope.turn_id == 1

    r = s.handle_event({"type": "interrupt", "op_index": 4})
    assert r.state is SessionState.LISTENING and s.turn_id == 2
    assert s.interrupted_position == BeatPosition("l1-b3", 2, 4)
    assert any(e.type == "stop_audio" and e.turn_id == 2 for e in r.outbound)

    r = s.handle_event({"type": "audio", "data": b"\x00\x01", "seq": 0})
    assert r.state is SessionState.LISTENING and s.audio_chunk_count == 1
    r = s.handle_event(
        {"type": "audio", "data": b"\x02", "final": True, "transcript": "Why 9 V?"}
    )
    assert r.state is SessionState.ANSWERING and s.turn_id == 3
    assert s.last_transcript == "Why 9 V?"

    assert s.finish_answering().state is SessionState.RESUMING
    r = s.finish_resuming()
    assert r.state is SessionState.TEACHING and s.turn_id == 4
    assert (s.beat_id, s.beat_index, s.op_index) == ("l1-b3", 2, 4)

    # beat_done advances within TEACHING without bumping the turn.
    r = s.handle_event({"type": "beat_done", "beat_id": "l1-b3", "turn_id": 4})
    assert r.state is SessionState.TEACHING and s.turn_id == 4
    assert s.beat_index == 3 and s.op_index == 0

    # --- WAITING: teacher asks, chat counts as the reply
    s.set_current_beat(beat_id="l1-b4", beat_index=3)
    raises(InvalidTransitionError, s.begin_answering)
    assert s.ask_question("What is the voltage?").state is SessionState.WAITING
    r = s.handle_event({"type": "chat", "text": "9 volts", "replying_to_teacher": True})
    assert r.state is SessionState.ANSWERING and r.replying_to_teacher
    assert s.pending_question is None

    # --- private chat during TEACHING never touches the floor
    s2 = LiveSession(session_id="s2")
    s2.handle_event({"type": "start"})
    r = s2.handle_event({"type": "chat", "text": "side question"})
    assert r.state is SessionState.TEACHING and r.routing == "private_chat"

    # --- pause / resume (event and method forms)
    r = s2.handle_event({"type": "pause", "op_index": 1})
    assert r.state is SessionState.PAUSED and s2.paused_from is SessionState.TEACHING
    assert s2.paused_position is not None and s2.paused_position.op_index == 1
    raises(InvalidTransitionError, s2.handle_event, {"type": "interrupt"})
    assert s2.resume().state is SessionState.TEACHING
    s2.pause()
    assert s2.handle_event({"type": "start"}).state is SessionState.TEACHING

    # --- stale / future turn rejection + envelope tags
    stale = Envelope("audio_chunk", "s2", 1, {"data": "x"})  # turn 1 < current
    assert s2.is_stale_turn(1) and not s2.is_current_turn(1)
    raises(StaleTurnError, s2.validate_envelope, stale)
    raises(StaleTurnError, s2.handle_event, {"type": "audio", "data": b"x", "turn_id": 1})
    raises(FutureTurnError, s2.check_turn, 999)
    raises(SessionMismatchError, s2.validate_envelope, Envelope("state", "other", s2.turn_id))
    tagged = s2.make_envelope("beat", {"beat_id": "l1-b9"})
    assert tagged.to_dict()["session_id"] == "s2" and tagged.to_dict()["turn_id"] == s2.turn_id

    # --- typed validation
    raises(EventValidationError, parse_event, {"type": "nope"})
    raises(EventValidationError, parse_event, {"type": "chat", "text": "   "})
    raises(EventValidationError, parse_event, {"type": "audio"})
    raises(EventValidationError, parse_event, {"type": "interrupt", "op_index": -1})
    raises(EventValidationError, parse_event, {"type": "chat", "text": "hi", "turn_id": -2})
    ev = validate_event({"type": "chat", "message": "alias works"}, session=s2)
    assert isinstance(ev, ChatEvent) and ev.text == "alias works"

    # --- invalid transitions are errors, not silent state changes
    s3 = LiveSession(session_id="s3")
    s3.handle_event({"type": "start"})
    raises(InvalidTransitionError, s3.finish_answering)
    raises(InvalidTransitionError, s3.transition, SessionState.RESUMING)
    assert s3.can_transition("LISTENING") and not s3.can_transition("RESUMING")

    # --- snapshot round-trip
    clone = LiveSession.from_snapshot(s.snapshot())
    assert clone.state is s.state and clone.turn_id == s.turn_id
    assert clone.session_id == s.session_id

    return True


self_check = run_self_check


if __name__ == "__main__":
    run_self_check()
    print("session self-check passed")
