"""The single LLM entry point for the whole engine.

Every agent node calls `complete` / `complete_json` here rather than any SDK, so
the model, the structured-output handling and the choice of backend live in one
place. The backends themselves are in `providers.py`; this module is the stable
surface they hide behind — swapping provider changes a setting, never a call site.

Configured through `LLM_PROVIDER` in .env:
  `anthropic` (default, mandated by the brief) · `google` · `ollama`

Headline metrics must come from the mandated provider. `require_mandated_model()`
exists so a script that produces reportable numbers can say so out loud instead of
relying on whoever runs it to remember.
"""

from __future__ import annotations

from typing import Any

from config.settings import settings
from rca.llm.providers import ModelSignature, get_provider, signature


class NonMandatedModelError(RuntimeError):
    """Raised when reportable output is requested from a development backend."""


def complete(
    system: str,
    user: str,
    *,
    max_tokens: int | None = None,
    cache_system: bool = True,
    effort: str | None = None,
) -> str:
    """Plain text completion (thinking blocks, where present, are dropped)."""
    return get_provider().complete(
        system, user, max_tokens=max_tokens, cache_system=cache_system, effort=effort
    )


def complete_json(
    system: str,
    user: str,
    schema: dict[str, Any],
    *,
    max_tokens: int | None = None,
    cache_system: bool = True,
    effort: str | None = None,
) -> dict[str, Any]:
    """Completion constrained to `schema`. Returns a parsed dict.

    Raises `ValueError` if the backend produced text that is not valid JSON — a
    real possibility on small local models, and one the caller must see rather
    than receive a silently empty result for.
    """
    return get_provider().complete_json(
        system, user, schema, max_tokens=max_tokens, cache_system=cache_system, effort=effort
    )


def model_signature() -> ModelSignature:
    """Which provider and model are configured, without contacting anything.

    Recorded into evaluation reports so a run on a free development backend can
    never be mistaken for one on the mandated model.
    """
    return signature()


def require_mandated_model(what: str = "this run") -> None:
    """Refuse to proceed unless the brief's mandated provider is configured.

    Called by anything whose output is meant to be reportable. Development on a
    free backend is legitimate and planned; presenting its numbers as the
    mandated model's would not be.
    """
    # Deliberately the same predicate the report is stamped with. These were two
    # separate checks -- this gate tested the provider, the stamp tested provider
    # and model -- so an Anthropic run on Haiku passed the gate as "reportable"
    # while the report recorded `is_mandated: false`. One definition, one answer.
    current = model_signature()
    if not current.is_mandated:
        raise NonMandatedModelError(
            f"{what} must run on the mandated model (Claude Opus 4.x), but "
            f"LLM_PROVIDER is {current.provider!r} ({current.model}). "
            "Set LLM_PROVIDER=anthropic and an Opus 4.x model in .env for reportable "
            "results, or pass the explicit development override if these numbers are "
            "not for the report."
        )
