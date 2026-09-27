"""Interchangeable LLM backends behind one interface.

The brief mandates Claude Opus 4.x, and every headline number must come from it.
The other backends exist for one reason: no API credit was available, and five
modules (the two baselines, verbalized confidence, the synthetic vignette factory,
the AgentClinic adapter) cannot be written -- let alone debugged -- without *some*
model. Building them against a free provider costs nothing and leaves the Opus
spend for the runs that actually go in the report.

Keeping the three side by side in one file is deliberate: the point of this layer
is that they are substitutable, and that is only checkable when the differences
are visible together.

Structured output is where they genuinely differ
------------------------------------------------
The whole agent depends on `complete_json` returning schema-valid JSON, and each
provider spells that differently:

- **Anthropic** -- `output_config.format` with a JSON Schema. Prefill is not an
  option here: it returns HTTP 400 on Opus 4.x.
- **Google** -- `response_schema`, which accepts a *subset* of JSON Schema. Keys
  like `additionalProperties` are rejected outright, so schemas are translated
  rather than passed through (see `to_openapi_schema`).
- **Ollama** -- `format` accepts a JSON Schema, but a small local model will still
  emit invalid JSON sometimes; the caller sees a `ValueError` rather than a
  half-parsed dict.

Every backend returns a plain `dict`, so `agent/nodes.py` never learns which one
it is talking to.
"""

from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Protocol, TypeVar

from config.settings import settings

T = TypeVar("T")

# HTTP statuses worth retrying: rate limits and transient capacity shortfalls.
# Free tiers return these routinely, and the pipeline makes roughly five calls per
# case -- so without a retry policy a normal evaluation run would record dozens of
# "failures" that were only the provider asking us to wait.
RETRYABLE_STATUSES = (429, 500, 502, 503, 504)
MAX_ATTEMPTS = 5


def _is_transport_error(exc: Exception) -> bool:
    """Whether this is a connection-level failure rather than a server reply.

    DNS lookups fail, sockets time out, links drop -- none of which carry an HTTP
    status, so status-based matching alone silently declines to retry them. A run
    of several hundred calls on a home connection will meet these, and treating
    them as permanent turned a momentary DNS outage into 39 recorded "failures"
    across an evaluation.
    """
    # `base.__name__`, not `type(base).__name__` -- the latter is the metaclass
    # ("type") for every entry and matches nothing.
    names = {base.__name__ for base in type(exc).__mro__}
    if names & {"ConnectError", "ConnectTimeout", "ReadTimeout", "WriteTimeout",
                "PoolTimeout", "ConnectionError", "ReadError", "RemoteProtocolError",
                "Timeout", "TimeoutError", "SSLError"}:
        return True
    # Some SDKs wrap the socket error; look one level down.
    cause = exc.__cause__ or exc.__context__
    return bool(cause) and cause is not exc and _is_transport_error(cause)


def _retry_after(exc: Exception) -> float | None:
    """The wait the provider explicitly asked for, in seconds.

    A 429 usually says exactly how long to back off ("Please retry in 18.3s",
    `retryDelay: '18s'`). Guessing with exponential backoff instead means either
    hammering a rate limit that has not lifted, or idling far longer than needed.
    Capped so a daily-quota message asking for hours cannot stall a run silently.
    """
    text = str(exc)
    for pattern in (r"retry in ([\d.]+)s", r"'retryDelay':\s*'(\d+)s'", r"retryDelay\":\s*\"(\d+)s"):
        found = re.search(pattern, text)
        if found:
            return min(float(found.group(1)) + 1.0, 120.0)
    return None


def _status_of(exc: Exception) -> int | None:
    """Best-effort HTTP status from an SDK exception, whatever its shape."""
    for attribute in ("status_code", "code", "status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if isinstance(status, int):
        return status
    # Last resort: the SDKs put the status at the front of the message.
    head = str(exc)[:5]
    return int(head[:3]) if head[:3].isdigit() else None


def with_retries(call: Callable[[], T], *, what: str, attempts: int = MAX_ATTEMPTS) -> T:
    """Run `call`, retrying transient provider errors with exponential backoff.

    Retried: the statuses in `RETRYABLE_STATUSES`, and connection-level failures,
    which carry no status at all. Not retried: a 400 (bad schema) or a 401 (bad
    key) will never succeed on a second try, and retrying them would turn a clear
    error into a slow one.
    """
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 -- re-raised below unless retryable
            status = _status_of(exc)
            transport = status is None and _is_transport_error(exc)
            if not (transport or status in RETRYABLE_STATUSES) or attempt == attempts - 1:
                raise
            last = exc
            # Prefer the provider's own instruction; fall back to exponential
            # backoff with jitter so parallel callers do not retry in lockstep.
            asked = _retry_after(exc)
            delay = asked if asked is not None else (2**attempt) + random.uniform(0, 1)
            reason = type(exc).__name__ if transport else f"HTTP {status}"
            print(f"    {what}: {reason}, retrying in {delay:.1f}s "
                  f"({attempt + 1}/{attempts - 1})")
            time.sleep(delay)
    raise RuntimeError(f"{what} failed after {attempts} attempts: {last}")

# JSON Schema keywords Gemini's response_schema rejects.
_UNSUPPORTED_BY_GOOGLE = {"additionalProperties", "$schema", "definitions", "$defs", "default"}


def to_openapi_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip the JSON Schema keywords Gemini's `response_schema` refuses.

    Gemini accepts an OpenAPI 3.0 subset, not full JSON Schema. Passing
    `additionalProperties` through raises a 400 with a message that does not name
    the offending key, so the translation happens here rather than being debugged
    per call site.
    """
    if not isinstance(schema, dict):
        return schema

    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _UNSUPPORTED_BY_GOOGLE:
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned[key] = {k: to_openapi_schema(v) for k, v in value.items()}
        elif key == "items":
            cleaned[key] = to_openapi_schema(value)
        elif isinstance(value, dict):
            cleaned[key] = to_openapi_schema(value)
        elif isinstance(value, list):
            cleaned[key] = [to_openapi_schema(v) if isinstance(v, dict) else v for v in value]
        else:
            cleaned[key] = value
    return cleaned


# The brief mandates Claude Opus 4.x. Matched as a prefix so a point release
# (claude-opus-4-8, -4-9, ...) still counts, while Haiku, Sonnet and Opus 3 do not.
MANDATED_MODEL_PREFIX = "claude-opus-4"


@dataclass(frozen=True)
class ModelSignature:
    """Which model actually answered -- recorded in every evaluation report.

    Without this, a development run on a free provider and a mandated run on Opus
    produce identical-looking numbers, and nothing in the artefacts distinguishes
    them.
    """

    provider: str
    model: str

    @property
    def is_mandated(self) -> bool:
        """Whether this is the model the brief actually mandates.

        The provider alone is not enough. The brief names **Claude Opus 4.x**, not
        Anthropic in general: a run on Haiku or Sonnet is as much a substitution as
        a run on Gemini, and stamping it "mandated" would let cheaper numbers into
        the report under the guarantee reserved for Opus. Checking the model id is
        what makes the guard mean what it says.
        """
        return self.provider == "anthropic" and self.model.startswith(MANDATED_MODEL_PREFIX)

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


class LLMProvider(Protocol):
    signature: ModelSignature

    def complete(self, system: str, user: str, **kwargs: Any) -> str: ...

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any], **kwargs: Any
    ) -> dict[str, Any]: ...


# --------------------------------------------------------------------------- #
# Anthropic -- the mandated backend                                             #
# --------------------------------------------------------------------------- #
class AnthropicProvider:
    """Claude Opus 4.x: adaptive thinking, effort control, prompt caching."""

    def __init__(self) -> None:
        self.signature = ModelSignature("anthropic", settings.model)
        self._cached = None

    @property
    def _client(self):
        # Built once and kept. A property that constructs a fresh client per call
        # drops its only reference as soon as the call expression finishes, so the
        # SDK's connection pool can be closed mid-request; it also discards the
        # pool between calls for no reason.
        if self._cached is None:
            import anthropic

            # An empty key lets the SDK resolve credentials from the environment
            # rather than forcing an explicit empty one.
            self._cached = (
                anthropic.Anthropic(api_key=settings.anthropic_api_key)
                if settings.anthropic_api_key
                else anthropic.Anthropic()
            )
        return self._cached

    def _thinking(self) -> dict[str, str]:
        return {"type": "disabled" if settings.thinking == "disabled" else "adaptive"}

    def _system_blocks(self, system: str, cache: bool) -> list[dict[str, Any]]:
        """Cacheable system prefix. Caching is a prefix match, so the caller must
        keep this stable and put per-case content in the user message."""
        block: dict[str, Any] = {"type": "text", "text": system}
        if cache:
            block["cache_control"] = {"type": "ephemeral"}
        return [block]

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int | None = None,
        cache_system: bool = True,
        effort: str | None = None,
        **_: Any,
    ) -> str:
        response = self._client.messages.create(
            model=settings.model,
            max_tokens=max_tokens or settings.max_tokens,
            thinking=self._thinking(),
            output_config={"effort": effort or settings.effort},
            system=self._system_blocks(system, cache_system),
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in response.content if b.type == "text")

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        *,
        max_tokens: int | None = None,
        cache_system: bool = True,
        effort: str | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        response = self._client.messages.create(
            model=settings.model,
            max_tokens=max_tokens or settings.max_tokens,
            thinking=self._thinking(),
            output_config={
                "effort": effort or settings.effort,
                "format": {"type": "json_schema", "schema": schema},
            },
            system=self._system_blocks(system, cache_system),
            messages=[{"role": "user", "content": user}],
        )
        text = next(b.text for b in response.content if b.type == "text")
        return json.loads(text)


# --------------------------------------------------------------------------- #
# Google -- free tier, development only                                         #
# --------------------------------------------------------------------------- #
class GoogleProvider:
    """Gemini via google-genai. No prompt caching and no effort control, so the
    system prompt is prepended as an instruction instead."""

    def __init__(self) -> None:
        self.signature = ModelSignature("google", settings.google_model)
        self._cached = None

    @property
    def _client(self):
        # Must be held, not rebuilt per call: `genai.Client(...).models.generate_content(...)`
        # leaves the Client itself unreferenced once the attribute lookup is done,
        # and garbage collection closes its transport mid-request --
        # "Cannot send a request, as the client has been closed".
        if self._cached is None:
            from google import genai
            from google.genai import types

            if not settings.google_api_key:
                raise RuntimeError(
                    "GOOGLE_API_KEY is not set. Create a free key at "
                    "https://aistudio.google.com/apikey and add it to .env"
                )
            # The timeout belongs on the client, so both `complete` and
            # `complete_json` inherit it and neither can be left uncovered.
            # Without it a hung request blocks forever: `with_retries` reacts to
            # errors, and a socket that never answers raises none. With it, the
            # stall becomes a ReadTimeout, which `_is_transport_error` already
            # classifies as retryable. HttpOptions.timeout is in milliseconds.
            self._cached = genai.Client(
                api_key=settings.google_api_key,
                http_options=types.HttpOptions(timeout=settings.request_timeout_s * 1000),
            )
        return self._cached

    def complete(
        self, system: str, user: str, *, max_tokens: int | None = None, **_: Any
    ) -> str:
        from google.genai import types

        response = with_retries(
            lambda: self._client.models.generate_content(
                model=settings.google_model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    max_output_tokens=max_tokens or settings.max_tokens,
                ),
            ),
            what=f"{self.signature} complete",
        )
        return response.text or ""

    def complete_json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        *,
        max_tokens: int | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        from google.genai import types

        response = with_retries(
            lambda: self._client.models.generate_content(
                model=settings.google_model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    max_output_tokens=max_tokens or settings.max_tokens,
                    response_mime_type="application/json",
                    response_schema=to_openapi_schema(schema),
                ),
            ),
            what=f"{self.signature} complete_json",
        )
        text = response.text or ""
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{self.signature} returned invalid JSON: {text[:200]}") from exc


# --------------------------------------------------------------------------- #
# Ollama -- local, no key, no network                                           #
# --------------------------------------------------------------------------- #
class OllamaProvider:
    """A local model through Ollama's HTTP API.

    The on-prem fallback the architecture always anticipated: usable with no key
    and no data leaving the machine, at the cost of speed and of a small model's
    weaker grip on structured output.
    """

    def __init__(self) -> None:
        self.signature = ModelSignature("ollama", settings.ollama_model)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        import requests

        response = requests.post(
            f"{settings.ollama_host.rstrip('/')}/api/chat", json=payload, timeout=600
        )
        response.raise_for_status()
        return response.json()

    def complete(self, system: str, user: str, **_: Any) -> str:
        payload = {
            "model": settings.ollama_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
        }
        return with_retries(lambda: self._post(payload), what=f"{self.signature} complete").get("message", {}).get("content", "")

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any], **_: Any
    ) -> dict[str, Any]:
        payload = {
            "model": settings.ollama_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": schema,
        }
        text = with_retries(lambda: self._post(payload), what=f"{self.signature} complete_json").get("message", {}).get("content", "")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{self.signature} returned invalid JSON: {text[:200]}") from exc


PROVIDERS = {
    "anthropic": AnthropicProvider,
    "google": GoogleProvider,
    "ollama": OllamaProvider,
}


@lru_cache(maxsize=1)
def get_provider() -> LLMProvider:
    """The configured backend, constructed once per process."""
    name = settings.llm_provider
    if name not in PROVIDERS:
        raise ValueError(f"unknown LLM_PROVIDER {name!r}; expected one of {sorted(PROVIDERS)}")
    return PROVIDERS[name]()


def signature() -> ModelSignature:
    """Which model is configured -- safe to call without contacting anything."""
    name = settings.llm_provider
    models = {
        "anthropic": settings.model,
        "google": settings.google_model,
        "ollama": settings.ollama_model,
    }
    return ModelSignature(name, models.get(name, "unknown"))
