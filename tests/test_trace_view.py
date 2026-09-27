"""The demo's reasoning timeline must reflect the path the engine actually took.

This grouping is what the transparency demo shows a viewer. If it invents steps
the pipeline never ran, or flattens the refinement loop into a single pass, the
demo misrepresents the engine — which is a worse failure here than in most UI
code, because showing the real reasoning path is the whole point of the screen.
"""

from __future__ import annotations

from demo.trace_view import NODE_LABELS, group_trace


def _labels(trace: list[str]) -> list[str]:
    return [label for label, _icon, _lines in group_trace(trace)]


def test_consecutive_lines_from_one_node_collapse_into_one_step():
    trace = [
        "evidence_retrieval: cause='SIADH' -> 4 passage(s)",
        "evidence_retrieval: cause='Hypovolaemic' -> 2 passage(s)",
    ]

    grouped = group_trace(trace)

    assert len(grouped) == 1
    assert grouped[0][0] == "Retrieving evidence"
    assert len(grouped[0][2]) == 2


def test_the_refinement_loop_stays_visible_as_a_second_pass():
    """The engine re-enters retrieval after refining. Collapsing both passes into
    one step would hide the loop, which is the part of the architecture the demo
    is meant to make legible."""
    trace = [
        "evidence_retrieval: pass one",
        "evidence_weighting: 3/5 survived",
        "refinement: one hypothesis under-documented",
        "evidence_retrieval: pass two",
    ]

    assert _labels(trace) == [
        "Retrieving evidence",
        "Weighing evidence, verifying citations",
        "Refining",
        "Retrieving evidence",
    ]


def test_indented_gate_lines_belong_to_the_gate_not_to_steps_of_their_own():
    """`abstain.py` writes its triggered rules and notes as indented continuation
    lines. Splitting those on ':' first invented phantom nodes called "rule R1"
    and "note", which appeared in the timeline as pipeline stages that do not
    exist."""
    trace = [
        "abstain_gate: abstained=True",
        "  rule R4: prediction set too wide",
        "  note: conformal degenerate on this presentation",
    ]

    grouped = group_trace(trace)

    assert len(grouped) == 1
    assert grouped[0][0] == "Abstention gate"
    assert len(grouped[0][2]) == 3
    assert "rule R4: prediction set too wide" in grouped[0][2]


def test_an_indented_line_with_nothing_above_it_becomes_its_own_step():
    """Defensive: a trace truncated by an error can start mid-block. With no step
    to attach to, the line is shown under its own raw prefix rather than being
    dropped or raising IndexError."""
    grouped = group_trace(["  note: orphaned"])

    assert len(grouped) == 1
    assert grouped[0][0] == "note"
    assert grouped[0][2] == ["orphaned"]


def test_an_unknown_prefix_is_shown_rather_than_dropped():
    """A node added to the pipeline later must still appear, under its raw name,
    instead of vanishing from the timeline."""
    labels = _labels(["brand_new_node: did something"])

    assert labels == ["brand_new_node"]


def test_blank_lines_do_not_become_steps():
    assert _labels(["", "   ", "ranking: SIADH > Hypovolaemic"]) == ["Ranking the differential"]


def test_every_label_carries_a_material_icon():
    """The timeline mixes labelled and fallback steps; a missing icon shows up as
    a blank column and reads like a rendering bug."""
    for label, icon in NODE_LABELS.values():
        assert label, "empty label"
        assert icon.startswith(":material/"), f"{label} has a non-Material icon: {icon}"
