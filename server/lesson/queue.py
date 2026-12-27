"""Deterministic beat queue for the live lesson board.

Pure Python only: no provider calls, no FastAPI, no clocks, no randomness.
The caller (planner/TTS/player) does the work the queue asks for; the queue
owns ordering, statuses, batching, and the interrupt/resume checkpoint.

Beat lifecycle::

    generating -> voicing -> ready -> playing -> done
                                   playing -> interrupted -> playing (resume)
    any active status -> error        done -> playing (replay)

Rules:

* Beats are played in enqueue order (``seq``), never completion order.
* ``ready`` means voiced and waiting. ``min_ready`` (default 2) is the
  low-water mark: :meth:`BeatQueue.work_plan` / ``claim_for_voicing`` say
  which generating beats to voice next and whether a new batch is needed,
  so at least two ready beats are kept waiting whenever the queue has
  unplayed beats that can still become ready.
* Every beat is tagged with ``session_id`` and ``turn_id``. Results that
  arrive tagged with an old turn (late TTS chunks, late voicing) are
  discarded by the ``mark_*``/``accept_*`` methods instead of changing
  state. Untagged (local) calls always apply to the current turn.
* ``interrupt()`` preserves the current beat plus its drawing and audio
  positions, then advances ``turn_id`` so remaining audio from the old
  turn is stale. ``resume()`` replays that same beat, in the new turn,
  at the preserved positions.

Example:

>>> q = BeatQueue(session_id="s1")
>>> beats = q.enqueue_batch([
...     {"id": "b1", "say": "A battery pushes charge around the loop."},
...     {"id": "b2", "say": "That push is voltage."},
...     {"id": "b3", "say": "More voltage means a stronger push."},
... ])
>>> [b.id for b in beats]
['b1', 'b2', 'b3']
>>> _ = q.claim_for_voicing(2)
>>> _ = q.mark_ready("b1")
>>> _ = q.mark_ready("b2")
>>> q.play_next().id
'b1'
>>> cp = q.interrupt(drawing_index=1, audio_position_ms=250)
>>> (cp.beat_id, cp.drawing_index, cp.audio_position_ms, q.turn_id)
('b1', 1, 250, 2)
>>> q.resume().id
'b1'
>>> q.complete("b1").status.value
'done'
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "Beat",
    "BeatQueue",
    "BeatStatus",
    "Status",
    "InterruptCheckpoint",
    "Checkpoint",
    "ResumePoint",
    "LessonQueue",
    "DEFAULT_MIN_READY",
    "DEFAULT_SESSION_ID",
]

DEFAULT_MIN_READY = 2
DEFAULT_SESSION_ID = "session-1"


class BeatStatus(StrEnum):
    """Lifecycle of one beat."""

    GENERATING = "generating"
    VOICING = "voicing"
    READY = "ready"
    PLAYING = "playing"
    DONE = "done"
    INTERRUPTED = "interrupted"
    ERROR = "error"

    def __str__(self) -> str:
        return self.value


Status = BeatStatus

_ALLOWED_TRANSITIONS: dict[BeatStatus, frozenset[BeatStatus]] = {
    BeatStatus.GENERATING: frozenset({BeatStatus.VOICING, BeatStatus.READY, BeatStatus.ERROR}),
    BeatStatus.VOICING: frozenset({BeatStatus.READY, BeatStatus.GENERATING, BeatStatus.ERROR}),
    BeatStatus.READY: frozenset({BeatStatus.PLAYING, BeatStatus.INTERRUPTED, BeatStatus.ERROR}),
    BeatStatus.PLAYING: frozenset({BeatStatus.DONE, BeatStatus.INTERRUPTED, BeatStatus.ERROR}),
    BeatStatus.INTERRUPTED: frozenset({BeatStatus.PLAYING, BeatStatus.READY, BeatStatus.ERROR}),
    BeatStatus.DONE: frozenset({BeatStatus.PLAYING}),
    BeatStatus.ERROR: frozenset({BeatStatus.GENERATING, BeatStatus.VOICING}),
}

_PENDING_STATUSES = frozenset(
    {BeatStatus.GENERATING, BeatStatus.VOICING, BeatStatus.READY, BeatStatus.PLAYING, BeatStatus.INTERRUPTED}
)

_ID_KEYS = ("id", "beat_id")
_SAY_KEYS = ("say", "text")
_BOARD_KEYS = ("board", "ops", "drawing", "actions")
_SESSION_KEYS = ("session_id", "sessionId", "session")
_TURN_KEYS = ("turn_id", "turnId", "turn")
_DRAWING_KEYS = ("drawing_index", "drawing_op_index", "op_index", "stroke_index")
_AUDIO_POS_KEYS = ("audio_position_ms", "audio_ms", "audio_position", "position_ms", "elapsed_ms")
_DURATION_KEYS = ("duration_ms", "audio_duration_ms", "duration")
_KNOWN_BEAT_KEYS = frozenset(
    [*_ID_KEYS, *_SAY_KEYS, *_BOARD_KEYS, *_SESSION_KEYS, *_TURN_KEYS, *_DRAWING_KEYS,
     *_AUDIO_POS_KEYS, *_DURATION_KEYS,
     "ask", "status", "seq", "batch_id", "batchId", "error", "extra"]
)


def _first_present(data: Mapping[str, Any], keys: Iterable[str]) -> tuple[str | None, Any]:
    for key in keys:
        if key in data:
            return key, data[key]
    return None, None


def _coerce_status(value: Any) -> BeatStatus:
    if isinstance(value, BeatStatus):
        return value
    if isinstance(value, str):
        try:
            return BeatStatus(value.strip().lower())
        except ValueError:
            pass
    raise ValueError(f"Unknown beat status: {value!r}.")


def _turn_value(value: Any) -> int | None:
    """Turn ids are ints; accept digit strings / integral floats from JSON."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


def _non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer.")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0.")
    return int(value)


def _resolve_alias_kwargs(kwargs: dict[str, Any], aliases: dict[str, tuple[str, ...]]) -> dict[str, Any]:
    """Pop alias spellings out of ``kwargs``; leftovers are caller errors."""
    resolved: dict[str, Any] = {}
    for canonical, names in aliases.items():
        for name in names:
            if name in kwargs:
                value = kwargs.pop(name)
                if value is not None and canonical not in resolved:
                    resolved[canonical] = value
    if kwargs:
        raise TypeError(f"Unexpected keyword argument(s): {', '.join(sorted(kwargs))}.")
    return resolved


@dataclass(init=False)
class Beat:
    """One spoken sentence (``say``) plus its board actions (``board``).

    ``text``/``ops`` and ``drawing_op_index``/``audio_ms`` are accepted as
    constructor aliases for ``say``/``board`` and the position fields.
    """

    id: str
    say: str = ""
    board: list[Any] = field(default_factory=list)
    ask: Any = None
    status: BeatStatus | str = BeatStatus.GENERATING
    session_id: str = ""
    turn_id: int = 0
    seq: int = 0
    batch_id: str | None = None
    error: str | None = None
    drawing_index: int = 0
    audio_position_ms: int = 0
    duration_ms: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        id: str,
        say: str = "",
        board: list[Any] | Mapping[str, Any] | tuple[Any, ...] | None = None,
        ask: Any = None,
        status: BeatStatus | str = BeatStatus.GENERATING,
        session_id: str = "",
        turn_id: int = 0,
        seq: int = 0,
        batch_id: str | None = None,
        error: str | None = None,
        drawing_index: int = 0,
        audio_position_ms: int = 0,
        duration_ms: int | None = None,
        extra: dict[str, Any] | None = None,
        *,
        text: str | None = None,
        ops: Iterable[Any] | None = None,
        drawing_op_index: int | None = None,
        audio_ms: int | None = None,
    ) -> None:
        self.id = id
        self.say = say if text is None else text
        self.board = list(ops) if ops is not None else ([] if board is None else board)  # type: ignore[arg-type]
        self.ask = ask
        self.status = status
        self.session_id = session_id
        self.turn_id = turn_id
        self.seq = seq
        self.batch_id = batch_id
        self.error = error
        self.drawing_index = drawing_index if drawing_op_index is None else drawing_op_index
        self.audio_position_ms = audio_position_ms if audio_ms is None else audio_ms
        self.duration_ms = duration_ms
        self.extra = {} if extra is None else extra
        self.__post_init__()

    def __post_init__(self) -> None:
        if isinstance(self.id, bool) or not isinstance(self.id, (str, int)):
            raise TypeError("Beat id must be a string.")
        self.id = str(self.id).strip()
        if not self.id:
            raise ValueError("Beat id must not be empty.")
        self.say = "" if self.say is None else str(self.say)
        if self.board is None:
            self.board = []
        elif isinstance(self.board, Mapping):
            self.board = [copy.deepcopy(dict(self.board))]
        elif isinstance(self.board, (list, tuple)):
            self.board = copy.deepcopy(list(self.board))
        else:
            raise TypeError("Beat board must be a list of actions.")
        self.ask = copy.deepcopy(self.ask)
        self.status = _coerce_status(self.status)
        self.session_id = "" if self.session_id is None else str(self.session_id).strip()
        self.turn_id = _non_negative_int("turn_id", self.turn_id)
        self.seq = _non_negative_int("seq", self.seq)
        if self.batch_id is not None:
            self.batch_id = str(self.batch_id).strip() or None
        self.error = None if self.error is None else str(self.error)
        self.drawing_index = _non_negative_int("drawing_index", self.drawing_index)
        self.audio_position_ms = _non_negative_int("audio_position_ms", self.audio_position_ms)
        if self.duration_ms is not None:
            self.duration_ms = _non_negative_int("duration_ms", self.duration_ms)
        if not isinstance(self.extra, dict):
            raise TypeError("Beat extra must be a dict.")
        self.extra = copy.deepcopy(dict(self.extra))

    @property
    def text(self) -> str:
        return self.say

    @text.setter
    def text(self, value: str) -> None:
        self.say = "" if value is None else str(value)

    @property
    def ops(self) -> list[Any]:
        return self.board

    @ops.setter
    def ops(self, value: Iterable[Any]) -> None:
        self.board = copy.deepcopy(list(value))

    @property
    def drawing_op_index(self) -> int:
        return self.drawing_index

    @drawing_op_index.setter
    def drawing_op_index(self, value: int) -> None:
        self.drawing_index = _non_negative_int("drawing_index", value)

    @property
    def audio_ms(self) -> int:
        """Alias for the played-so-far audio position, in milliseconds."""
        return self.audio_position_ms

    @audio_ms.setter
    def audio_ms(self, value: int) -> None:
        self.audio_position_ms = _non_negative_int("audio_position_ms", value)

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = copy.deepcopy(self.extra)
        result.update(
            {
                "id": self.id,
                "say": self.say,
                "board": copy.deepcopy(self.board),
                "ask": copy.deepcopy(self.ask),
                "status": self.status.value,
                "session_id": self.session_id,
                "turn_id": self.turn_id,
                "seq": self.seq,
                "batch_id": self.batch_id,
                "error": self.error,
                "drawing_index": self.drawing_index,
                "audio_position_ms": self.audio_position_ms,
                "duration_ms": self.duration_ms,
            }
        )
        return result

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        seq: int = 0,
        batch_id: str | None = None,
        session_id: str = "",
        turn_id: int | None = None,
    ) -> Beat:
        """Build a beat from an architecture-doc beat dict.

        Accepts ``say``/``text`` and ``board``/``ops`` spellings; unknown
        keys are preserved in ``extra``. ``session_id``/``turn_id`` are
        defaults used only when the dict carries no tag of its own.
        """
        if not isinstance(data, Mapping):
            raise TypeError("Beat data must be a mapping.")
        _, beat_id = _first_present(data, _ID_KEYS)
        _, say = _first_present(data, _SAY_KEYS)
        _, board = _first_present(data, _BOARD_KEYS)
        session_key, session_value = _first_present(data, _SESSION_KEYS)
        turn_key, turn_value = _first_present(data, _TURN_KEYS)
        _, drawing = _first_present(data, _DRAWING_KEYS)
        _, audio_pos = _first_present(data, _AUDIO_POS_KEYS)
        _, duration = _first_present(data, _DURATION_KEYS)

        if turn_key is not None:
            parsed_turn = _turn_value(turn_value)
            if parsed_turn is None or parsed_turn < 0:
                raise ValueError("turn_id must be a non-negative integer.")
        else:
            parsed_turn = 0 if turn_id is None else _non_negative_int("turn_id", turn_id)

        extra = {key: copy.deepcopy(value) for key, value in data.items() if key not in _KNOWN_BEAT_KEYS}
        if isinstance(data.get("extra"), dict):
            extra.update(copy.deepcopy(dict(data["extra"])))

        return cls(
            id=f"beat-{seq}" if beat_id in (None, "") else beat_id,
            say="" if say is None else say,
            board=[] if board is None else board,
            ask=data.get("ask"),
            status=data.get("status", BeatStatus.GENERATING),
            session_id=session_value if session_key is not None else session_id,
            turn_id=parsed_turn,
            seq=seq,
            batch_id=data.get("batch_id", data.get("batchId", batch_id)),
            error=data.get("error"),
            drawing_index=0 if drawing is None else drawing,
            audio_position_ms=0 if audio_pos is None else audio_pos,
            duration_ms=duration,
            extra=extra,
        )


@dataclass
class InterruptCheckpoint:
    """Where playback stopped when a beat was interrupted.

    ``turn_id`` is the turn that was interrupted; ``new_turn_id`` is the
    queue's turn afterwards, which is what ``resume()`` tags the beat with.
    """

    beat_id: str
    drawing_index: int = 0
    audio_position_ms: int = 0
    session_id: str = ""
    turn_id: int = 0
    new_turn_id: int = 0
    beat: Beat | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.beat_id = str(self.beat_id).strip()
        if not self.beat_id:
            raise ValueError("Checkpoint beat_id must not be empty.")
        self.drawing_index = _non_negative_int("drawing_index", self.drawing_index)
        self.audio_position_ms = _non_negative_int("audio_position_ms", self.audio_position_ms)
        self.session_id = "" if self.session_id is None else str(self.session_id).strip()
        self.turn_id = _non_negative_int("turn_id", self.turn_id)
        self.new_turn_id = _non_negative_int("new_turn_id", self.new_turn_id)

    @property
    def drawing_op_index(self) -> int:
        return self.drawing_index

    @property
    def audio_ms(self) -> int:
        return self.audio_position_ms

    @property
    def op_index(self) -> int:
        return self.drawing_index

    def to_dict(self) -> dict[str, Any]:
        return {
            "beat_id": self.beat_id,
            "drawing_index": self.drawing_index,
            "drawing_op_index": self.drawing_index,
            "audio_position_ms": self.audio_position_ms,
            "audio_ms": self.audio_position_ms,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "new_turn_id": self.new_turn_id,
        }


Checkpoint = InterruptCheckpoint
ResumePoint = InterruptCheckpoint


class BeatQueue:
    """Ordered beat queue with batching, turn tags, and interrupt/resume.

    ``mark_*`` methods return ``None`` (and change nothing) when the
    supplied ``session_id``/``turn_id`` tags are stale; unknown beat ids
    raise ``KeyError`` and illegal transitions raise ``ValueError``.
    """

    def __init__(
        self,
        session_id: str | None = None,
        *,
        min_ready: int = DEFAULT_MIN_READY,
        turn_id: int = 1,
    ) -> None:
        if session_id is None:
            session_id = DEFAULT_SESSION_ID
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty string.")
        self._session_id = session_id.strip()
        self._min_ready = _non_negative_int("min_ready", min_ready)
        self._turn_id = _non_negative_int("turn_id", turn_id)
        if self._turn_id < 1:
            raise ValueError("turn_id must be >= 1.")
        self._beats: list[Beat] = []
        self._by_id: dict[str, Beat] = {}
        self._next_seq = 1
        self._next_batch = 1
        self._checkpoint: InterruptCheckpoint | None = None

    # -- basic state ---------------------------------------------------------

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def turn_id(self) -> int:
        return self._turn_id

    @property
    def current_turn_id(self) -> int:
        return self._turn_id

    @property
    def min_ready(self) -> int:
        return self._min_ready

    @property
    def target_ready(self) -> int:
        return self._min_ready

    @property
    def beats(self) -> tuple[Beat, ...]:
        return tuple(self._beats)

    @property
    def checkpoint(self) -> InterruptCheckpoint | None:
        return self._checkpoint

    @property
    def current(self) -> Beat | None:
        """The playing beat, else the interrupted beat awaiting resume."""
        for beat in self._beats:
            if beat.status is BeatStatus.PLAYING:
                return beat
        return self._interrupted_beat()

    current_beat = current

    def __len__(self) -> int:
        return len(self._beats)

    def __iter__(self) -> Any:
        return iter(tuple(self._beats))

    def __contains__(self, beat_id: object) -> bool:
        if isinstance(beat_id, Beat):
            return beat_id.id in self._by_id
        return isinstance(beat_id, str) and beat_id in self._by_id

    def __getitem__(self, key: str | int | slice) -> Any:
        if isinstance(key, str):
            beat = self._by_id.get(key)
            if beat is None:
                raise KeyError(key)
            return beat
        return tuple(self._beats)[key]

    def get(self, beat_id: str) -> Beat | None:
        return self._by_id.get(beat_id)

    def counts(self) -> dict[str, int]:
        result = {status.value: 0 for status in BeatStatus}
        for beat in self._beats:
            result[beat.status.value] += 1
        return result

    def snapshot(self) -> list[dict[str, Any]]:
        return [beat.to_dict() for beat in self._beats]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self._session_id,
            "turn_id": self._turn_id,
            "min_ready": self._min_ready,
            "counts": self.counts(),
            "beats": self.snapshot(),
            "checkpoint": self._checkpoint.to_dict() if self._checkpoint else None,
        }

    @property
    def ready_count(self) -> int:
        return sum(1 for beat in self._beats if beat.status is BeatStatus.READY)

    def _count(self, status: BeatStatus) -> int:
        return sum(1 for beat in self._beats if beat.status is status)

    # -- turn tags -------------------------------------------------------------

    def _tags_stale(self, session_id: Any = None, turn_id: Any = None) -> bool:
        if session_id is not None and str(session_id).strip() != self._session_id:
            return True
        if turn_id is not None:
            parsed = _turn_value(turn_id)
            if parsed is None or parsed != self._turn_id:
                return True
        return False

    def is_current(self, session_id: Any = None, turn_id: Any = None) -> bool:
        return not self._tags_stale(session_id, turn_id)

    def is_stale(self, session_id: Any = None, turn_id: Any = None) -> bool:
        return self._tags_stale(session_id, turn_id)

    accepts = is_current

    def accept_chunk(self, session_id: Any = None, turn_id: Any = None, beat_id: str | None = None) -> bool:
        """True if an async chunk may still be used (tags current, beat known)."""
        if self._tags_stale(session_id, turn_id):
            return False
        return beat_id is None or beat_id in self._by_id

    def _item_stale(self, item: Any) -> bool:
        if isinstance(item, Beat):
            if item.session_id and item.session_id != self._session_id:
                return True
            return item.turn_id != 0 and item.turn_id != self._turn_id
        if isinstance(item, Mapping):
            session_key, session_value = _first_present(item, _SESSION_KEYS)
            if session_key is not None and session_value not in (None, ""):
                if str(session_value).strip() != self._session_id:
                    return True
            turn_key, turn_value = _first_present(item, _TURN_KEYS)
            if turn_key is not None:
                parsed = _turn_value(turn_value)
                if parsed is None or parsed != self._turn_id:
                    return True
        return False

    def accept_beat(self, item: Any) -> bool:
        """True if a beat arriving from elsewhere belongs to the current turn."""
        return not self._item_stale(item)

    accepts_beat = accept_beat

    def new_turn(self) -> int:
        """Advance the turn; results tagged with earlier turns go stale."""
        self._turn_id += 1
        return self._turn_id

    begin_turn = new_turn
    next_turn = new_turn

    def discard_stale(self) -> int:
        """Drop pending beats tagged with another session/turn.

        Done beats (kept for replay), the playing beat, the interrupted
        beat awaiting resume, and error records are preserved.
        """
        kept: list[Beat] = []
        removed = 0
        for beat in self._beats:
            stale_tag = (beat.session_id and beat.session_id != self._session_id) or (
                beat.turn_id != 0 and beat.turn_id != self._turn_id
            )
            if stale_tag and beat.status in _PENDING_STATUSES - {BeatStatus.PLAYING, BeatStatus.INTERRUPTED}:
                removed += 1
                del self._by_id[beat.id]
                if self._checkpoint and self._checkpoint.beat_id == beat.id:
                    self._checkpoint = None
            else:
                kept.append(beat)
        self._beats = kept
        return removed

    purge_stale = discard_stale

    # -- enqueueing ------------------------------------------------------------

    def _coerce_item(self, item: Any, seq: int, batch_id: str) -> Beat | None:
        """Convert one batch item; ``None`` means stale-tagged, discard it."""
        if isinstance(item, Beat):
            if self._item_stale(item):
                return None
            return Beat(
                id=item.id,
                say=item.say,
                board=item.board,
                ask=item.ask,
                status=item.status,
                session_id=item.session_id or self._session_id,
                turn_id=item.turn_id or self._turn_id,
                seq=seq,
                batch_id=batch_id,
                error=item.error,
                drawing_index=item.drawing_index,
                audio_position_ms=item.audio_position_ms,
                duration_ms=item.duration_ms,
                extra=item.extra,
            )
        if isinstance(item, Mapping):
            if self._item_stale(item):
                return None
            return Beat.from_dict(
                item, seq=seq, batch_id=batch_id,
                session_id=self._session_id, turn_id=self._turn_id,
            )
        if isinstance(item, str):
            return Beat(
                id=f"beat-{seq}", say=item, session_id=self._session_id,
                turn_id=self._turn_id, seq=seq, batch_id=batch_id,
            )
        raise TypeError(f"Beats must be Beat, mapping, or str items, got {type(item).__name__}.")

    def enqueue_batch(
        self,
        beats: Iterable[Beat | Mapping[str, Any] | str] | Beat | Mapping[str, Any] | str,
        batch_id: str | None = None,
    ) -> list[Beat]:
        """Append one batch in order and return the accepted beats.

        Items explicitly tagged with another session/turn are discarded.
        Duplicate ids (or invalid items) abort the whole batch unchanged.
        """
        if beats is None:
            raise TypeError("beats must be an iterable of beats.")
        if batch_id is None:
            batch = f"batch-{self._next_batch}"
            auto_batch = True
        else:
            batch = str(batch_id).strip()
            if not batch:
                raise ValueError("batch_id must not be empty.")
            auto_batch = False
        items: list[Any]
        if isinstance(beats, (Beat, Mapping, str)):
            items = [beats]
        else:
            items = list(beats)

        converted: list[Beat] = []
        seen = set(self._by_id)
        seq = self._next_seq
        for item in items:
            beat = self._coerce_item(item, seq, batch)
            if beat is None:
                continue
            if beat.id in seen:
                raise ValueError(f"Duplicate beat id: {beat.id!r}.")
            seen.add(beat.id)
            converted.append(beat)
            seq += 1
        if converted:
            self._beats.extend(converted)
            for beat in converted:
                self._by_id[beat.id] = beat
            self._next_seq = seq
            if auto_batch:
                self._next_batch += 1
        return converted

    def enqueue(
        self,
        beat: Beat | Mapping[str, Any] | str,
        batch_id: str | None = None,
    ) -> Beat | None:
        """Enqueue one beat; ``None`` if it carried stale turn tags."""
        accepted = self.enqueue_batch([beat], batch_id=batch_id)
        return accepted[0] if accepted else None

    add_beat = enqueue
    push = enqueue

    def batches(self) -> dict[str, list[Beat]]:
        result: dict[str, list[Beat]] = {}
        for beat in self._beats:
            result.setdefault(beat.batch_id or "", []).append(beat)
        return result

    # -- status transitions ------------------------------------------------------

    def _get_or_raise(self, beat_id: str) -> Beat:
        beat = self._by_id.get(beat_id)
        if beat is None:
            raise KeyError(f"Unknown beat id: {beat_id!r}.")
        return beat

    def transition(
        self,
        beat_id: str,
        status: BeatStatus | str,
        *,
        session_id: Any = None,
        turn_id: Any = None,
        error: str | None = None,
    ) -> Beat | None:
        """Move one beat to ``status``; ``None`` if the tags were stale."""
        if self._tags_stale(session_id, turn_id):
            return None
        target = _coerce_status(status)
        beat = self._get_or_raise(beat_id)
        if target is BeatStatus.INTERRUPTED:
            self.interrupt(beat_id, beat.drawing_index, beat.audio_position_ms)
            return beat
        if beat.status is target:
            if target is BeatStatus.ERROR and error is not None:
                beat.error = str(error)
            return beat
        if target not in _ALLOWED_TRANSITIONS[beat.status]:
            raise ValueError(
                f"Cannot move beat {beat_id!r} from {beat.status.value} to {target.value}."
            )
        beat.status = target
        if target in (BeatStatus.GENERATING, BeatStatus.VOICING, BeatStatus.READY, BeatStatus.PLAYING):
            beat.session_id = self._session_id
            beat.turn_id = self._turn_id
        if target is BeatStatus.ERROR:
            beat.error = str(error) if error is not None else (beat.error or "error")
        elif error is None and target is not BeatStatus.ERROR:
            beat.error = None
        if target is BeatStatus.DONE and self._checkpoint and self._checkpoint.beat_id == beat.id:
            self._checkpoint = None
        return beat

    def mark_voicing(self, beat_id: str, *, session_id: Any = None, turn_id: Any = None) -> Beat | None:
        return self.transition(beat_id, BeatStatus.VOICING, session_id=session_id, turn_id=turn_id)

    def mark_ready(self, beat_id: str, *, session_id: Any = None, turn_id: Any = None) -> Beat | None:
        return self.transition(beat_id, BeatStatus.READY, session_id=session_id, turn_id=turn_id)

    def mark_error(
        self,
        beat_id: str,
        error: str | None = None,
        *,
        session_id: Any = None,
        turn_id: Any = None,
    ) -> Beat | None:
        return self.transition(beat_id, BeatStatus.ERROR, session_id=session_id, turn_id=turn_id, error=error)

    fail = mark_error

    # -- keeping two ready beats -------------------------------------------------

    def _voice_wanted(self, count: int | None) -> int:
        if count is not None:
            return _non_negative_int("count", count)
        return max(0, self._min_ready - self.ready_count - self._count(BeatStatus.VOICING))

    def voice_candidates(self, count: int | None = None) -> list[Beat]:
        """Generating beats that should be voiced next, in order (no mutation)."""
        wanted = self._voice_wanted(count)
        generating = [b for b in self._beats if b.status is BeatStatus.GENERATING]
        return generating[:wanted]

    def claim_for_voicing(
        self,
        count: int | None = None,
        *,
        session_id: Any = None,
        turn_id: Any = None,
    ) -> list[Beat]:
        """Move the next generating beats to ``voicing``.

        With no ``count``, claims exactly the deficit below ``min_ready``
        ready beats (ready + already voicing), so two beats end up voiced
        and waiting whenever enough generating beats exist.
        """
        if self._tags_stale(session_id, turn_id):
            return []
        claimed: list[Beat] = []
        for beat in self.voice_candidates(count):
            moved = self.transition(beat.id, BeatStatus.VOICING)
            if moved is not None:
                claimed.append(moved)
        return claimed

    def has_min_ready(self) -> bool:
        return self.ready_count >= self._min_ready

    def needs_more_ready(self) -> bool:
        """True while ready < min_ready and something can still become ready."""
        if self.ready_count >= self._min_ready:
            return False
        return self._count(BeatStatus.VOICING) > 0 or self._count(BeatStatus.GENERATING) > 0

    def needs_voicing(self) -> bool:
        return bool(self.voice_candidates())

    def needs_generation(self) -> bool:
        """Low-water mark: few unplayed beats remain, request the next batch."""
        pending = sum(self._count(status) for status in _PENDING_STATUSES)
        return pending <= self._min_ready

    should_generate_more = needs_generation

    def work_plan(self) -> dict[str, Any]:
        """What the caller should do next: generate a batch, voice beats."""
        return {
            "session_id": self._session_id,
            "turn_id": self._turn_id,
            "min_ready": self._min_ready,
            "ready_count": self.ready_count,
            "generate": self.needs_generation(),
            "voice_ids": [beat.id for beat in self.voice_candidates()],
            "ready_ids": [b.id for b in self._beats if b.status is BeatStatus.READY],
        }

    # -- playing -------------------------------------------------------------------

    def _interrupted_beat(self, beat_id: str | None = None) -> Beat | None:
        if beat_id is not None:
            beat = self._by_id.get(beat_id)
            return beat if beat is not None and beat.status is BeatStatus.INTERRUPTED else None
        if self._checkpoint is not None:
            beat = self._by_id.get(self._checkpoint.beat_id)
            if beat is not None and beat.status is BeatStatus.INTERRUPTED:
                return beat
        for beat in self._beats:
            if beat.status is BeatStatus.INTERRUPTED:
                return beat
        return None

    def peek_ready(self) -> Beat | None:
        for beat in self._beats:
            if beat.status is BeatStatus.READY:
                return beat
        return None

    def play_next(self, *, session_id: Any = None, turn_id: Any = None) -> Beat | None:
        """Start the next beat playing.

        An interrupted beat resumes first (positions preserved); otherwise
        the earliest ready beat plays. Returns ``None`` when nothing is
        ready yet. Raises ``ValueError`` if a beat is already playing.
        """
        if self._tags_stale(session_id, turn_id):
            return None
        playing = self.current
        if playing is not None and playing.status is BeatStatus.PLAYING:
            raise ValueError(f"Beat {playing.id!r} is already playing; complete it first.")
        interrupted = self._interrupted_beat()
        if interrupted is not None:
            return self.transition(interrupted.id, BeatStatus.PLAYING)
        nxt = self.peek_ready()
        if nxt is None:
            return None
        return self.transition(nxt.id, BeatStatus.PLAYING)

    next_beat = play_next

    def complete(
        self,
        beat_id: str | None = None,
        *,
        session_id: Any = None,
        turn_id: Any = None,
    ) -> Beat | None:
        """Mark the playing beat (or ``beat_id``) done; kept for replay."""
        if self._tags_stale(session_id, turn_id):
            return None
        if beat_id is None:
            current = self.current
            if current is None or current.status is not BeatStatus.PLAYING:
                return None
            beat_id = current.id
        return self.transition(beat_id, BeatStatus.DONE, session_id=session_id, turn_id=turn_id)

    mark_done = complete
    finish_beat = complete
    finish_current = complete

    def replay(self, beat_id: str, *, session_id: Any = None, turn_id: Any = None) -> Beat | None:
        """Play a done beat again from the start (positions reset to 0)."""
        if self._tags_stale(session_id, turn_id):
            return None
        beat = self._get_or_raise(beat_id)
        if beat.status is not BeatStatus.DONE:
            raise ValueError(f"Only a done beat can be replayed; {beat_id!r} is {beat.status.value}.")
        playing = self.current
        if playing is not None and playing.status is BeatStatus.PLAYING:
            raise ValueError(f"Beat {playing.id!r} is already playing; complete it first.")
        beat.drawing_index = 0
        beat.audio_position_ms = 0
        return self.transition(beat_id, BeatStatus.PLAYING)

    # -- interrupt / resume ---------------------------------------------------------

    def interrupt(
        self,
        beat_id: str | None = None,
        drawing_index: int = 0,
        audio_position_ms: int = 0,
        *,
        session_id: Any = None,
        turn_id: Any = None,
        **position_aliases: Any,
    ) -> InterruptCheckpoint | None:
        """Stop the playing beat, save its place, and advance the turn.

        ``beat_id`` defaults to the playing beat. Positions default to 0;
        ``drawing_op_index``/``op_index`` and ``audio_ms``/``position_ms``
        spellings are accepted as aliases. Interrupting an already
        interrupted beat only updates the saved positions (no extra turn
        bump). Returns ``None`` when there is nothing to interrupt or the
        supplied tags are stale.
        """
        aliases = _resolve_alias_kwargs(
            position_aliases,
            {
                "drawing_index": _DRAWING_KEYS[1:],
                "audio_position_ms": tuple(k for k in _AUDIO_POS_KEYS if k != "audio_position_ms"),
            },
        )
        if "drawing_index" in aliases:
            drawing_index = aliases["drawing_index"]
        if "audio_position_ms" in aliases:
            audio_position_ms = aliases["audio_position_ms"]
        if self._tags_stale(session_id, turn_id):
            return None

        if beat_id is not None:
            beat = self._get_or_raise(beat_id)
        else:
            beat = self.current
            if beat is None:
                return None
        if beat.status not in (BeatStatus.PLAYING, BeatStatus.INTERRUPTED):
            raise ValueError(f"Beat {beat.id!r} is {beat.status.value}; only a playing beat can be interrupted.")

        drawing_index = _non_negative_int("drawing_index", drawing_index)
        audio_position_ms = _non_negative_int("audio_position_ms", audio_position_ms)
        beat.drawing_index = drawing_index
        beat.audio_position_ms = audio_position_ms

        if beat.status is BeatStatus.INTERRUPTED:
            checkpoint = self._checkpoint
            if checkpoint is None or checkpoint.beat_id != beat.id:
                checkpoint = InterruptCheckpoint(
                    beat_id=beat.id, drawing_index=drawing_index,
                    audio_position_ms=audio_position_ms, session_id=self._session_id,
                    turn_id=self._turn_id, new_turn_id=self._turn_id, beat=beat,
                )
                self._checkpoint = checkpoint
            else:
                checkpoint.drawing_index = drawing_index
                checkpoint.audio_position_ms = audio_position_ms
            return checkpoint

        old_turn = self._turn_id
        beat.status = BeatStatus.INTERRUPTED
        self._turn_id += 1
        beat.session_id = self._session_id
        beat.turn_id = self._turn_id
        checkpoint = InterruptCheckpoint(
            beat_id=beat.id, drawing_index=drawing_index,
            audio_position_ms=audio_position_ms, session_id=self._session_id,
            turn_id=old_turn, new_turn_id=self._turn_id, beat=beat,
        )
        self._checkpoint = checkpoint
        return checkpoint

    def resume(
        self,
        beat_id: str | None = None,
        *,
        drawing_index: int | None = None,
        audio_position_ms: int | None = None,
        session_id: Any = None,
        turn_id: Any = None,
        **position_aliases: Any,
    ) -> Beat | None:
        """Replay the interrupted beat in the current turn, place preserved."""
        aliases = _resolve_alias_kwargs(
            position_aliases,
            {
                "drawing_index": _DRAWING_KEYS[1:],
                "audio_position_ms": tuple(k for k in _AUDIO_POS_KEYS if k != "audio_position_ms"),
            },
        )
        if "drawing_index" in aliases:
            drawing_index = aliases["drawing_index"]
        if "audio_position_ms" in aliases:
            audio_position_ms = aliases["audio_position_ms"]
        if self._tags_stale(session_id, turn_id):
            return None
        beat = self._interrupted_beat(beat_id) if beat_id is not None else self._interrupted_beat()
        if beat is None:
            if beat_id is not None:
                known = self._get_or_raise(beat_id)
                if known.status is BeatStatus.PLAYING:
                    return known
                raise ValueError(f"Beat {beat_id!r} is {known.status.value}; nothing to resume.")
            return None
        playing = self.current
        if playing is not None and playing.status is BeatStatus.PLAYING and playing.id != beat.id:
            raise ValueError(f"Beat {playing.id!r} is already playing; complete it first.")
        if drawing_index is not None:
            beat.drawing_index = _non_negative_int("drawing_index", drawing_index)
        if audio_position_ms is not None:
            beat.audio_position_ms = _non_negative_int("audio_position_ms", audio_position_ms)
        if self._checkpoint and self._checkpoint.beat_id == beat.id:
            self._checkpoint.drawing_index = beat.drawing_index
            self._checkpoint.audio_position_ms = beat.audio_position_ms
        return self.transition(beat.id, BeatStatus.PLAYING)

    resume_interrupted = resume

    def update_position(
        self,
        beat_id: str | None = None,
        *,
        drawing_index: int | None = None,
        audio_position_ms: int | None = None,
        **position_aliases: Any,
    ) -> Beat | None:
        """Record live playback progress on the current/explicit beat."""
        aliases = _resolve_alias_kwargs(
            position_aliases,
            {
                "drawing_index": _DRAWING_KEYS[1:],
                "audio_position_ms": tuple(k for k in _AUDIO_POS_KEYS if k != "audio_position_ms"),
            },
        )
        if "drawing_index" in aliases:
            drawing_index = aliases["drawing_index"]
        if "audio_position_ms" in aliases:
            audio_position_ms = aliases["audio_position_ms"]
        beat = self._get_or_raise(beat_id) if beat_id is not None else self.current
        if beat is None:
            return None
        if drawing_index is not None:
            beat.drawing_index = _non_negative_int("drawing_index", drawing_index)
        if audio_position_ms is not None:
            beat.audio_position_ms = _non_negative_int("audio_position_ms", audio_position_ms)
        if self._checkpoint and self._checkpoint.beat_id == beat.id:
            self._checkpoint.drawing_index = beat.drawing_index
            self._checkpoint.audio_position_ms = beat.audio_position_ms
        return beat


LessonQueue = BeatQueue
