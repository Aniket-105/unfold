"""Stream Sarvam chat completions as an async iterator of text fragments.

Example:
    async for fragment in stream_chat_completions(
        api_key, messages, model="sarvam-105b"
    ):
        ...

SSE ``data:`` events are parsed incrementally and only
``choices[*].delta.content`` text is yielded. ``[DONE]`` or end-of-body ends
iteration. Provider errors (non-2xx HTTP bodies and SSE ``error`` payloads)
raise :class:`SarvamStreamError` with the status/payload preserved.
``httpx.TimeoutException``/``httpx.RequestError`` and cancellation propagate
unchanged after cleanup. Breaking out of iteration or calling ``aclose()``
closes the line iterator and the response (and any internally created
client) via context managers; a caller-supplied ``client`` is never closed
by this adapter.

The API key must be supplied by the caller; this module does not read the
environment or any other credential source.
"""

from __future__ import annotations

import codecs
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack
from typing import Any

import httpx

__all__ = [
    "DEFAULT_BASE_URL",
    "SarvamStreamError",
    "stream_chat",
    "stream_chat_completions",
]

DEFAULT_BASE_URL = "https://api.sarvam.ai"
_DONE = "[DONE]"


class SarvamStreamError(RuntimeError):
    """Provider error from Sarvam, with raw details preserved.

    Attributes:
        message: Provider-supplied message (or raw body / fallback text).
        status_code: HTTP status when known, else ``None``.
        code: Provider error ``code`` when present.
        error_type / type: Provider error ``type`` when present.
        payload: Decoded JSON payload when the body/event was JSON.
        error: The payload's ``error`` value when present, else ``None``.
        raw: Raw response/event text when available.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: Any = None,
        error_type: str | None = None,
        payload: Any = None,
        raw: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.error_type = error_type
        self.type = error_type
        self.payload = payload
        self.error = payload.get("error") if isinstance(payload, Mapping) else None
        self.raw = raw


def _provider_error(
    payload: Any,
    *,
    status_code: int | None = None,
    raw: str | None = None,
    fallback: str = "Sarvam chat completion failed.",
) -> SarvamStreamError:
    error_obj = payload.get("error") if isinstance(payload, Mapping) else None
    message: Any = None
    code: Any = None
    error_type: Any = None
    if isinstance(error_obj, Mapping):
        message = error_obj.get("message") or error_obj.get("detail")
        code = error_obj.get("code")
        error_type = error_obj.get("type")
    elif isinstance(error_obj, str):
        message = error_obj
    if not message and isinstance(payload, Mapping):
        message = payload.get("message") or payload.get("detail")
        if isinstance(message, Mapping):
            message = message.get("message") or message.get("detail")
        if code is None:
            code = payload.get("code")
    if message is not None and not isinstance(message, str):
        message = str(message)
    if not message and raw:
        message = raw.strip()
    if not message:
        message = fallback
    return SarvamStreamError(
        str(message),
        status_code=status_code,
        code=code,
        error_type=str(error_type) if error_type is not None else None,
        payload=payload,
        raw=raw,
    )


async def _error_from_response(response: Any) -> SarvamStreamError:
    status_code = getattr(response, "status_code", None)
    aread = getattr(response, "aread", None)
    body = await aread() if callable(aread) else getattr(response, "content", b"") or b""
    if isinstance(body, (bytes, bytearray)):
        raw = body.decode("utf-8", errors="replace")
    elif body:
        raw = str(body)
    else:
        raw = ""
    payload: Any = None
    if raw.strip():
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = None
    if isinstance(status_code, int):
        fallback = f"Sarvam chat completion failed with HTTP {status_code}."
    else:
        status_code = None
        fallback = "Sarvam chat completion failed."
    return _provider_error(
        payload, status_code=status_code, raw=raw or None, fallback=fallback
    )


def _content_fragments(content: Any) -> list[str]:
    if isinstance(content, str):
        return [content] if content else []
    if isinstance(content, list):
        fragments: list[str] = []
        for part in content:
            if isinstance(part, str):
                if part:
                    fragments.append(part)
            elif isinstance(part, Mapping):
                text = part.get("text") or part.get("content")
                if isinstance(text, str):
                    if text:
                        fragments.append(text)
                elif isinstance(text, list):
                    fragments.extend(_content_fragments(text))
        return fragments
    return []


def _extract_content(payload: Mapping[str, Any]) -> list[str]:
    choices = payload.get("choices")
    if isinstance(choices, list):
        fragments: list[str] = []
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            picked: list[str] = []
            delta = choice.get("delta")
            if isinstance(delta, Mapping):
                picked = _content_fragments(delta.get("content"))
            if not picked:
                message = choice.get("message")
                if isinstance(message, Mapping):
                    picked = _content_fragments(message.get("content"))
            if not picked:
                picked = _content_fragments(choice.get("text"))
            fragments.extend(picked)
        return fragments
    # Tolerate simple non-streaming shapes sent on the same connection.
    fragments = _content_fragments(payload.get("content"))
    if fragments:
        return fragments
    message = payload.get("message")
    if isinstance(message, Mapping):
        return _content_fragments(message.get("content"))
    return _content_fragments(payload.get("text"))


def _is_error_response(response: Any) -> bool:
    is_error = getattr(response, "is_error", None)
    if isinstance(is_error, bool):
        return is_error
    status = getattr(response, "status_code", None)
    return isinstance(status, int) and status >= 400


async def _decode_byte_lines(chunks: AsyncIterator[Any]) -> AsyncIterator[str]:
    """Yield complete lines from a byte-chunk iterator (fallback path)."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buffer = ""
    async for chunk in chunks:
        if isinstance(chunk, (bytes, bytearray)):
            buffer += decoder.decode(bytes(chunk))
        else:
            buffer += str(chunk)
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            yield line.rstrip("\r")
    buffer += decoder.decode(b"", final=True)
    if buffer:
        yield buffer.rstrip("\r")


async def stream_chat_completions(
    api_key: str,
    messages: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    model: str = "sarvam-105b",
    base_url: str = DEFAULT_BASE_URL,
    timeout: float | httpx.Timeout | None = 90.0,
    client: httpx.AsyncClient | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    extra_body: Mapping[str, Any] | None = None,
) -> AsyncIterator[str]:
    """Yield assistant text fragments from Sarvam ``/v2/chat/completions``.

    Args:
        api_key: Sarvam subscription key, sent as ``api-subscription-key``.
        messages: OpenAI-style message mappings, or a full request-body
            mapping (which is then used as-is, apart from ``stream``).
        model: Model name used when ``messages`` is a message sequence.
        base_url: API origin; requests go to ``{base_url}/v2/chat/completions``.
        timeout: Applied to the internally created client when ``client``
            is not supplied. A supplied client's own timeout governs.
        client: Optional caller-owned ``httpx.AsyncClient`` (not closed here).
        transport: Optional transport for the internally created client.
        extra_body: Extra request-body fields, merged over the defaults
            (``stream`` is always forced to ``True``).

    Raises:
        ValueError: If ``api_key`` is empty.
        SarvamStreamError: On HTTP errors, SSE ``error`` payloads, or
            malformed SSE data; provider details are preserved on it.
        httpx.TimeoutException / httpx.RequestError: Propagated unchanged.
        asyncio.CancelledError: Propagated after response cleanup.
    """
    key = api_key.strip() if isinstance(api_key, str) else ""
    if not key:
        raise ValueError("api_key must be a non-empty string")
    if isinstance(messages, Mapping):
        body: dict[str, Any] = dict(messages)
        if model is not None:
            body.setdefault("model", model)
    elif isinstance(messages, (str, bytes)):
        raise TypeError(
            "messages must be a sequence of message mappings or a request-body mapping"
        )
    else:
        body = {"model": model, "messages": list(messages)}
    if extra_body:
        body.update(extra_body)
    body["stream"] = True
    url = f"{(base_url or DEFAULT_BASE_URL).rstrip('/')}/v2/chat/completions"
    headers = {
        "api-subscription-key": key,
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    async with AsyncExitStack() as stack:
        http_client = client
        if http_client is None:
            http_client = await stack.enter_async_context(
                httpx.AsyncClient(timeout=timeout, transport=transport)
            )
        async with http_client.stream(
            "POST", url, headers=headers, json=body
        ) as response:
            if _is_error_response(response):
                raise await _error_from_response(response)
            if hasattr(response, "aiter_bytes"):
                lines: AsyncIterator[Any] = _decode_byte_lines(response.aiter_bytes())
            else:
                lines = response.aiter_lines()

            pending_event = ""
            pending_data: list[str] = []
            try:
                async for chunk in lines:
                    if isinstance(chunk, (bytes, bytearray)):
                        text = bytes(chunk).decode("utf-8", errors="replace")
                    else:
                        text = str(chunk)
                    # Split only on SSE line endings (\r\n, \r, \n) so Unicode
                    # separators (\u2028, \u2029, etc.) inside JSON payloads stay intact.
                    for line in re.split(r"\r\n|\r|\n", text):
                        stripped = line.strip()
                        if not stripped:
                            if pending_data:
                                data = "\n".join(pending_data)
                                event = pending_event
                                pending_data = []
                                pending_event = ""
                                if data == _DONE:
                                    return
                                try:
                                    payload = json.loads(data)
                                except ValueError as exc:
                                    message = (
                                        data
                                        if event == "error"
                                        else "Received malformed SSE data from Sarvam."
                                    )
                                    raise SarvamStreamError(message, raw=data) from exc
                                if event == "error":
                                    raise _provider_error(
                                        payload,
                                        raw=data,
                                        fallback="Sarvam stream reported an error.",
                                    )
                                if not isinstance(payload, Mapping):
                                    raise SarvamStreamError(
                                        "Sarvam sent a non-object streaming event.",
                                        payload=payload,
                                        raw=data,
                                    )
                                if payload.get("error"):
                                    raise _provider_error(payload, raw=data)
                                for fragment in _extract_content(payload):
                                    yield fragment
                            else:
                                pending_event = ""
                            continue
                        if stripped.startswith(":"):
                            continue
                        if stripped.startswith("event:"):
                            pending_event = stripped[len("event:") :].strip().lower()
                            continue
                        if stripped.startswith("id:") or stripped.startswith("retry:"):
                            continue
                        if stripped.startswith("data:"):
                            value = line[line.index(":") + 1 :]
                            if value.startswith(" "):
                                value = value[1:]
                            pending_data.append(value)
                            continue
                        # Non-SSE fallback line (raw JSON chunk)
                        pending_data.append(stripped)
                if pending_data:
                    data = "\n".join(pending_data)
                    event = pending_event
                    pending_data = []
                    if data == _DONE:
                        return
                    try:
                        payload = json.loads(data)
                    except ValueError as exc:
                        message = (
                            data
                            if event == "error"
                            else "Received malformed SSE data from Sarvam."
                        )
                        raise SarvamStreamError(message, raw=data) from exc
                    if event == "error":
                        raise _provider_error(
                            payload,
                            raw=data,
                            fallback="Sarvam stream reported an error.",
                        )
                    if not isinstance(payload, Mapping):
                        raise SarvamStreamError(
                            "Sarvam sent a non-object streaming event.",
                            payload=payload,
                            raw=data,
                        )
                    if payload.get("error"):
                        raise _provider_error(payload, raw=data)
                    for fragment in _extract_content(payload):
                        yield fragment
            finally:
                close_lines = getattr(lines, "aclose", None)
                if callable(close_lines):
                    await close_lines()


# Short alias for callers that prefer it.
stream_chat = stream_chat_completions
