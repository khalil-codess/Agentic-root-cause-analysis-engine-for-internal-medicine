"""Tests for the interchangeable LLM backends.

Two things matter here and neither is about generating text. First, the structured
output contract must survive translation between providers — the whole agent
collapses if `complete_json` stops returning schema-valid dicts. Second, a run on
a free development backend must never be presentable as a run on the mandated
model.
"""

from __future__ import annotations

import pytest

from config.settings import settings
from rca.agent.nodes import HYPOTHESIS_SCHEMA, WEIGHTING_SCHEMA
from rca.llm.client import NonMandatedModelError, model_signature, require_mandated_model
from rca.llm.providers import (
    _is_transport_error,
    _status_of,
    with_retries,
    PROVIDERS,
    AnthropicProvider,
    GoogleProvider,
    ModelSignature,
    OllamaProvider,
    get_provider,
    to_openapi_schema,
)


@pytest.fixture
def provider(monkeypatch):
    """Switch backend for one test, clearing the cached instance."""

    def _set(name: str):
        monkeypatch.setattr(settings, "llm_provider", name)
        get_provider.cache_clear()
        return name

    yield _set
    get_provider.cache_clear()


def _contains_key(node, key: str) -> bool:
    if isinstance(node, dict):
        return key in node or any(_contains_key(v, key) for v in node.values())
    if isinstance(node, list):
        return any(_contains_key(v, key) for v in node)
    return False


# --------------------------------------------------------------------------- #
# Schema translation                                                           #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("schema", [HYPOTHESIS_SCHEMA, WEIGHTING_SCHEMA])
def test_translation_removes_keywords_gemini_rejects(schema):
    """Gemini's response_schema takes an OpenAPI subset. Passing
    `additionalProperties` through returns a 400 whose message does not name the
    offending key, so the agent's real schemas are checked here."""
    assert _contains_key(schema, "additionalProperties")
    assert not _contains_key(to_openapi_schema(schema), "additionalProperties")


def test_translation_keeps_the_parts_that_constrain_the_output():
    """Stripping too much would be worse than stripping too little: `required` and
    `enum` are what make the returned JSON usable without re-validation."""
    translated = to_openapi_schema(WEIGHTING_SCHEMA)

    assert _contains_key(translated, "required")
    assert _contains_key(translated, "enum")
    assert translated["properties"]["evidence"]["items"]["properties"]["polarity"]["enum"] == [
        "supports",
        "contradicts",
    ]


def test_translation_reaches_nested_structures():
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "items": {
                "type": "array",
                "items": {"type": "object", "additionalProperties": False,
                          "properties": {"x": {"type": "string"}}},
            }
        },
    }
    translated = to_openapi_schema(schema)
    assert not _contains_key(translated, "additionalProperties")
    assert translated["properties"]["items"]["items"]["properties"]["x"]["type"] == "string"


def test_translation_leaves_a_clean_schema_alone():
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    assert to_openapi_schema(schema) == schema


def test_translation_tolerates_non_dict_input():
    assert to_openapi_schema("not a schema") == "not a schema"


# --------------------------------------------------------------------------- #
# Provider selection                                                           #
# --------------------------------------------------------------------------- #
def test_every_declared_provider_can_be_constructed(provider):
    for name in PROVIDERS:
        provider(name)
        assert get_provider() is not None


def test_unknown_provider_is_refused(provider):
    provider("gpt-9000")
    with pytest.raises(ValueError, match="unknown LLM_PROVIDER"):
        get_provider()


@pytest.mark.parametrize(
    ("name", "cls"),
    [("anthropic", AnthropicProvider), ("google", GoogleProvider), ("ollama", OllamaProvider)],
)
def test_the_configured_backend_is_the_one_returned(provider, name, cls):
    provider(name)
    assert isinstance(get_provider(), cls)


def test_signature_needs_no_network(provider):
    """Reports which model is configured without contacting anything, so an
    evaluation report can be stamped even when the run failed."""
    provider("google")
    assert model_signature() == ModelSignature("google", settings.google_model)


# --------------------------------------------------------------------------- #
# The integrity guard                                                          #
# --------------------------------------------------------------------------- #
def test_only_anthropic_counts_as_the_mandated_model(provider):
    provider("anthropic")
    assert model_signature().is_mandated

    for name in ("google", "ollama"):
        provider(name)
        assert not model_signature().is_mandated


def test_a_cheaper_anthropic_model_is_not_the_mandated_one(provider, monkeypatch):
    """The brief names Claude Opus 4.x, not Anthropic in general. Matching on the
    provider alone would stamp a Haiku run "mandated" and let its numbers into the
    report under a guarantee reserved for Opus."""
    provider("anthropic")
    for cheaper in ("claude-haiku-4-5-20251001", "claude-sonnet-5", "claude-3-opus-20240229"):
        monkeypatch.setattr(settings, "model", cheaper)
        assert not model_signature().is_mandated, f"{cheaper} must not count as mandated"


def test_an_opus_4_point_release_still_counts_as_mandated(provider, monkeypatch):
    """Matched as a prefix: the brief says Opus 4.x, so a point release qualifies
    and does not need the guard edited on every bump."""
    provider("anthropic")
    for release in ("claude-opus-4-8", "claude-opus-4-9"):
        monkeypatch.setattr(settings, "model", release)
        assert model_signature().is_mandated


# --------------------------------------------------------------------------- #
# Call timeouts                                                                #
# --------------------------------------------------------------------------- #
def test_the_google_client_carries_a_request_timeout(monkeypatch):
    """`with_retries` reacts to errors, and a socket that never answers raises
    none — so without a ceiling a hung call stalls the whole run silently. This
    was measured: a corpus build blocked for minutes on flat CPU with the
    connection still open. Constructing the client contacts nothing."""
    monkeypatch.setattr(settings, "google_api_key", "test-key-not-used")
    monkeypatch.setattr(settings, "request_timeout_s", 42)

    client = GoogleProvider()._client

    # The SDK takes milliseconds; the setting is in seconds.
    assert client._api_client._http_options.timeout == 42_000


def test_reportable_output_is_refused_on_a_development_backend(provider):
    """Development on a free provider is planned and legitimate; presenting its
    numbers as the mandated model's is not."""
    provider("google")
    with pytest.raises(NonMandatedModelError, match="mandated model"):
        require_mandated_model("the final evaluation")


def test_the_gate_and_the_report_stamp_agree_on_a_cheaper_anthropic_model(provider, monkeypatch):
    """The gate tested the provider while the stamp tested provider *and* model,
    so a Haiku run passed as "reportable" and was then recorded
    `is_mandated: false`. Whichever way that disagreement is read, one of the two
    is lying to the reader."""
    provider("anthropic")
    monkeypatch.setattr(settings, "model", "claude-haiku-4-5-20251001")

    assert not model_signature().is_mandated
    with pytest.raises(NonMandatedModelError, match="Opus 4.x"):
        require_mandated_model("the final evaluation")


def test_the_refusal_names_the_backend_actually_in_use(provider):
    """An error that does not say what is configured sends the reader to the wrong
    file."""
    provider("ollama")
    with pytest.raises(NonMandatedModelError, match="ollama"):
        require_mandated_model()


def test_mandated_backend_passes_the_guard(provider):
    provider("anthropic")
    require_mandated_model()  # must not raise


# --------------------------------------------------------------------------- #
# Failure modes                                                                #
# --------------------------------------------------------------------------- #
def test_google_without_a_key_says_where_to_get_one(monkeypatch, provider):
    monkeypatch.setattr(settings, "google_api_key", "")
    provider("google")
    with pytest.raises(RuntimeError, match="aistudio.google.com"):
        get_provider()._client


# --------------------------------------------------------------------------- #
# Retries                                                                      #
# --------------------------------------------------------------------------- #
class _HttpError(Exception):
    def __init__(self, status: int) -> None:
        self.status_code = status
        super().__init__(f"{status} boom")


@pytest.fixture(autouse=True)
def _no_backoff_sleep(monkeypatch):
    """Retries are tested for their control flow, not their wall-clock delay."""
    monkeypatch.setattr("rca.llm.providers.time.sleep", lambda _seconds: None)


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_transient_provider_errors_are_retried(status):
    """A free tier returns these routinely, and the pipeline makes ~5 calls per
    case: without retries a normal run records dozens of false failures."""
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise _HttpError(status)
        return "ok"

    assert with_retries(flaky, what="test", attempts=4) == "ok"
    assert attempts["n"] == 3


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_permanent_errors_are_not_retried(status):
    """A bad schema or a bad key will never succeed on a second try; retrying
    would only turn a clear error into a slow one."""
    attempts = {"n": 0}

    def broken():
        attempts["n"] += 1
        raise _HttpError(status)

    with pytest.raises(_HttpError):
        with_retries(broken, what="test", attempts=4)
    assert attempts["n"] == 1


def test_the_original_error_survives_the_retry_budget():
    """Exhausting retries must not replace the provider's message with a generic
    one — the status is what tells the reader whether to wait or fix something."""
    with pytest.raises(_HttpError, match="503"):
        with_retries(lambda: (_ for _ in ()).throw(_HttpError(503)), what="test", attempts=3)


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (_HttpError(503), 503),
        (Exception("429 RESOURCE_EXHAUSTED"), 429),
        (Exception("no status here"), None),
    ],
)
def test_status_is_recovered_whatever_shape_the_sdk_error_takes(exc, expected):
    """The SDKs disagree about where the status lives: an attribute on one, the
    head of the message on another."""
    assert _status_of(exc) == expected


class ConnectError(Exception):
    """Stands in for httpx.ConnectError.

    Named exactly like the real class on purpose: transport errors are recognised
    by class name, so a stand-in with a different name would test nothing."""


def test_connection_failures_are_retried_even_without_a_status():
    """Regression: a momentary DNS outage produced 39 recorded "failures" across an
    evaluation because status-based matching saw no HTTP status and gave up."""
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ConnectError("[Errno 11001] getaddrinfo failed")
        return "ok"

    assert with_retries(flaky, what="test", attempts=4) == "ok"
    assert attempts["n"] == 3


def test_a_transport_error_wrapped_by_an_sdk_is_still_recognised():
    """SDKs re-raise socket errors inside their own exception types."""
    wrapper = RuntimeError("request failed")
    wrapper.__cause__ = ConnectError("getaddrinfo failed")
    assert _is_transport_error(wrapper)


def test_an_ordinary_error_is_not_mistaken_for_a_transport_failure():
    """Retrying a genuine bug would hide it behind four slow repeats."""
    assert not _is_transport_error(ValueError("schema is wrong"))


def test_a_call_that_succeeds_immediately_is_not_retried():
    attempts = {"n": 0}

    def fine():
        attempts["n"] += 1
        return "ok"

    assert with_retries(fine, what="test") == "ok"
    assert attempts["n"] == 1
