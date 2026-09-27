"""Turn the engine's flat reasoning trace into a step timeline.

The pipeline writes one audit line per action, each prefixed by the node that
emitted it. Rendered as-is that is a wall of log text; grouped on the prefix it
becomes the path the engine actually walked, which is the thing the demo exists
to show.

Kept out of `app.py` so it can be tested without importing a Streamlit script
(importing one executes the whole page).
"""

from __future__ import annotations

# prefix -> (human label, Material Symbols icon)
NODE_LABELS: dict[str, tuple[str, str]] = {
    "input": ("Reading the case", ":material/input:"),
    "hypothesis_generation": ("Generating hypotheses", ":material/lightbulb:"),
    "hypothesis-reject": ("Rejecting off-ontology causes", ":material/block:"),
    "evidence_retrieval": ("Retrieving evidence", ":material/search:"),
    "evidence_weighting": ("Weighing evidence, verifying citations", ":material/balance:"),
    "citation-reject": ("Rejecting ungroundable claims", ":material/link_off:"),
    "hypothesis-drop": ("Dropping causes with no grounded evidence", ":material/delete:"),
    "refinement": ("Refining", ":material/autorenew:"),
    "ranking": ("Ranking the differential", ":material/sort:"),
    "verbalized": ("Eliciting the model's own confidence", ":material/psychology:"),
    "calibration": ("Calibrating confidence", ":material/tune:"),
    "abstain_gate": ("Abstention gate", ":material/gavel:"),
}

FALLBACK_ICON = ":material/chevron_right:"


def group_trace(trace: list[str]) -> list[tuple[str, str, list[str]]]:
    """Group a flat reasoning trace into (label, icon, lines) per pipeline node.

    Consecutive lines from the same node collapse into one step. A node that
    appears again later -- the refinement loop re-enters retrieval -- opens a new
    step, so the timeline shows the loop instead of flattening it.
    """
    grouped: list[tuple[str, str, list[str]]] = []
    for line in trace:
        if not line.strip():
            continue

        # The gate emits its triggered rules and notes as indented continuation
        # lines ("  rule R1: ...", "  note: ..."). They belong to the step above,
        # not to steps of their own -- splitting on ":" first would turn "rule R1"
        # and "note" into phantom pipeline nodes.
        if line[:1].isspace() and grouped:
            grouped[-1][2].append(line.strip())
            continue

        prefix = line.split(":", 1)[0].strip()
        label, icon = NODE_LABELS.get(prefix, (prefix or "step", FALLBACK_ICON))
        detail = line.split(":", 1)[1].strip() if ":" in line else line.strip()

        if grouped and grouped[-1][0] == label:
            grouped[-1][2].append(detail)
        else:
            grouped.append((label, icon, [detail]))
    return grouped
