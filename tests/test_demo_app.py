"""The demo must at least render.

`demo/app.py` is a deliverable of the brief (§8.3, the reasoning-transparency
demo) and it had no test of any kind: a typo in it was discoverable only by
opening a browser, and only if someone thought to open the right mode.

`AppTest` runs the page headlessly, in-process, with no browser and no server.
Crucially it also makes no model calls here — every expensive path in the app
sits behind a button, and this test never presses one. So it guards imports,
layout and the initial render of each mode without spending a request.

It does not attempt to test the engine; that is what the rest of the suite is
for. It tests that the window onto the engine opens.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

# Absolute: AppTest resolves a relative path against the file that calls it,
# which is this one, so "demo/app.py" would be looked for under tests/.
APP = str(Path(__file__).resolve().parent.parent / "demo" / "app.py")
TIMEOUT = 120


@pytest.fixture(scope="module")
def app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    return at


def test_the_demo_renders_without_raising(app: AppTest):
    assert not app.exception, [e.value for e in app.exception]


def test_the_model_badge_is_present_on_first_paint(app: AppTest):
    """The integrity signal is the one thing that must never be missing: it is
    what stops a development-backend run being read as a mandated one. It is
    rendered before any user interaction, so a viewer cannot reach the outputs
    without passing it."""
    banners = [w.value for w in app.warning] + [s.value for s in app.success]

    assert any("Model:" in text for text in banners), banners


def test_the_live_consultation_offers_its_controls(app: AppTest):
    """Default mode. If these disappear -- a renamed widget, a layout change that
    swallows them -- the demo still renders, and is unusable."""
    labels = [b.label for b in app.button]

    assert "Assess the case" in labels
    assert "Run to a decision" in labels
    assert "Reset conversation" in labels


@pytest.mark.parametrize(
    ("mode", "expected_button"),
    [
        ("Automated consultation", "Start consultation"),
        ("Static analysis", "Run analysis"),
    ],
)
def test_each_mode_renders_and_offers_its_entry_point(mode: str, expected_button: str):
    """Switching mode changes which widgets exist, so a break in one mode is
    invisible from the others. Each is rendered here; none is run."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    at.radio[0].set_value(mode).run()

    assert not at.exception, [e.value for e in at.exception]
    assert expected_button in [b.label for b in at.button]


def test_no_model_call_is_made_just_by_opening_the_page(monkeypatch):
    """Rendering must stay free. If an expensive call ever migrates out from
    behind a button, a demo left open on a projector would burn quota on every
    rerun -- and on this project's free tier, that is the evaluation budget."""
    import rca.pipeline

    def fail(*_args, **_kwargs):  # pragma: no cover - the point is that it is not hit
        raise AssertionError("run_rca was called during a plain page render")

    monkeypatch.setattr(rca.pipeline, "run_rca", fail)

    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()

    assert not at.exception, [e.value for e in at.exception]
