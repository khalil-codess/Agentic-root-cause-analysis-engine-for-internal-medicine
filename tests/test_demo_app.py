"""The consultation app must open, and must not spend a model call to do it.

`AppTest` runs the page headlessly and in-process -- no browser, no server. The
tests below never reach the engine: the only path to it is submitting a valid
case, and the ones that submit deliberately submit an invalid one.

That restraint is the point of the last test. On this project's free tier the
request budget *is* the evaluation budget, so an engine call escaping from
behind a user action -- into a plain render, or a rerun triggered by a widget --
would quietly bill every refresh of a page left open on a projector.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

# Absolute: AppTest resolves a relative path against the file that calls it,
# which is this one, so "demo/app.py" would be looked for under tests/.
APP = str(Path(__file__).resolve().parent.parent / "demo" / "app.py")
TIMEOUT = 120


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


@pytest.fixture(scope="module")
def app() -> AppTest:
    return _app()


def test_the_app_renders_without_raising(app: AppTest):
    assert not app.exception, [e.value for e in app.exception]


def test_it_opens_on_intake(app: AppTest):
    """The three phases are a state machine; landing anywhere but intake on a
    fresh session means the initial state leaked from somewhere."""
    assert app.session_state["phase"] == "intake"
    assert "Start the consultation" in [b.label for b in app.button]


def test_the_model_in_use_is_stated_before_any_result(app: AppTest):
    """A development backend and the mandated model produce identical-looking
    output, so which one answered has to be visible without scrolling to a
    footer."""
    captions = " ".join(c.value for c in app.caption)

    assert "google" in captions or "anthropic" in captions or "ollama" in captions, captions


def test_a_case_with_no_story_is_refused_rather_than_sent(monkeypatch):
    """The history of present illness is the engine's entire starting point.
    Submitting without one used to be worth a model call to discover; it is now
    refused before the call, which this test pins by making any call fail."""
    import rca.pipeline

    monkeypatch.setattr(
        rca.pipeline, "run_rca",
        lambda *_a, **_k: pytest.fail("the engine was called on an empty case"),
    )

    at = _app()
    at.button[0].click().run()

    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["phase"] == "intake", "advanced past intake on an empty case"
    assert at.warning, "no warning shown for a case with no story"


def test_no_model_call_is_made_just_by_opening_the_page(monkeypatch):
    """Rendering must stay free."""
    import rca.pipeline

    monkeypatch.setattr(
        rca.pipeline, "run_rca",
        lambda *_a, **_k: pytest.fail("run_rca was called during a plain page render"),
    )

    at = _app()

    assert not at.exception, [e.value for e in at.exception]
