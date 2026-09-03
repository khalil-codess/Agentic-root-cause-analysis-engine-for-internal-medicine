"""Live reasoning-transparency demo for the RCA engine.

    streamlit run demo/app.py

This is a thin UI over the real pipeline (`rca.pipeline.run_rca`) -- every run here
hits the actual LangGraph agent, the actual Qdrant knowledge base, and the actual
configured LLM. Nothing shown is precomputed or mocked, which is the point: the
brief asks for a "reasoning-transparency demo", and transparency about a system
that isn't actually running is not transparency.

Kept intentionally honest rather than polished where the two conflict: the model
badge and the DEVELOPMENT-RUN warning mirror exactly what `eval/run_eval.py`
stamps on every evaluation report, so a viewer sees the same integrity signal
here as in the written results.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

import streamlit as st  # noqa: E402

from config.settings import settings  # noqa: E402
from rca.schemas import LabValue, PatientCase, RankedDifferential  # noqa: E402

PRESENTATIONS = ("hyponatremia", "anaemia", "dyspnea")
PRESENTATION_LABELS = {
    "hyponatremia": "Hyponatraemia",
    "anaemia": "Anaemia",
    "dyspnea": "Unexplained dyspnoea",
}

st.set_page_config(page_title="RCA -- Reasoning Transparency Demo", page_icon="\U0001fa7a", layout="wide")


# --------------------------------------------------------------------------- #
# Data loading (cheap, no LLM -- safe to call on every rerun)                   #
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_case_library() -> dict[str, list[Path]]:
    """Every real case this repo ships with, grouped by provenance."""
    groups = {
        "Evaluation demo case": settings.data_dir / "eval_cases",
        "Case reports (PMC, open access)": settings.data_dir / "case_reports",
        "Synthetic vignettes (vetted, coverage only)": settings.data_dir / "synthetic",
    }
    return {label: sorted(path.glob("*.json")) for label, path in groups.items() if path.exists()}


@st.cache_data(show_spinner=False)
def ontology_causes(presentation: str) -> list[str]:
    from rca.ontology.build import load_ontology
    from rca.ontology.graph import causes_for

    return causes_for(load_ontology(), presentation)


def model_badge() -> None:
    from rca.llm.client import model_signature

    try:
        signature = model_signature()
    except Exception as exc:  # noqa: BLE001
        st.error(f"LLM backend not configured: {exc}")
        return

    if signature.is_mandated:
        st.success(f"**Model:** {signature}  --  the brief's mandated reasoning model.")
    else:
        st.warning(
            f"**Model:** {signature}  --  **development backend, not the mandated "
            "Claude Opus 4.x.** Outputs below are real and unmocked, but headline "
            "metrics must not be reported from this backend. See `docs/rapport.md` §7."
        )


# --------------------------------------------------------------------------- #
# Rendering helpers                                                            #
# --------------------------------------------------------------------------- #
CITATION_URL = re.compile(r"\[(https?://[^\]]+)\]\s*$")


def render_citation(citation: str | None) -> str:
    if not citation:
        return "*(no citation)*"
    match = CITATION_URL.search(citation)
    if not match:
        return citation
    url = match.group(1)
    label = citation[: match.start()].strip()
    return f"[{label}]({url})"


def render_case(case: PatientCase) -> None:
    cols = st.columns([1, 2])
    with cols[0]:
        st.markdown("**Demographics**")
        if case.demographics:
            for key, value in case.demographics.items():
                st.write(f"- {key}: {value}")
        st.markdown("**Past history**")
        st.write(", ".join(case.pmh) or "--")
        st.markdown("**Medications**")
        st.write(", ".join(case.medications) or "--")
    with cols[1]:
        st.markdown("**History of present illness**")
        st.write(case.hpi or "--")

    if case.labs:
        st.markdown("**Laboratory values**")
        import pandas as pd

        rows = [
            {
                "Test": lab.name.replace("_", " "),
                "Value": lab.value,
                "Unit": lab.unit or "",
                "Reference range": (
                    f"{lab.reference_low}-{lab.reference_high}"
                    if lab.reference_low is not None and lab.reference_high is not None
                    else "--"
                ),
                "Flag": lab.flag,
            }
            for lab in case.labs
        ]
        df = pd.DataFrame(rows)

        def highlight_flag(value: str) -> str:
            colour = {"low": "#D19B4F", "high": "#9E3B36"}.get(value, "")
            return f"color: {colour}; font-weight: 600" if colour else ""

        st.dataframe(df.style.map(highlight_flag, subset=["Flag"]), hide_index=True, width="stretch")


def render_differential(differential: RankedDifferential) -> None:
    if differential.abstained:
        st.error(f"**DECISION: ABSTAIN / ESCALATE**  \n{differential.escalation_reason or '(no reason given)'}")
    else:
        st.success("**DECISION: commit**")

    if not differential.hypotheses:
        st.info("No hypothesis survived citation grounding.")
        return

    for rank, hypothesis in enumerate(differential.hypotheses, 1):
        confidence = hypothesis.calibrated_confidence or 0.0
        ruled_out = not hypothesis.supporting and hypothesis.contradicting
        title = f"{rank}. {hypothesis.cause}"
        if ruled_out:
            title += "  --  considered and ruled out"

        with st.container(border=True):
            head = st.columns([3, 1, 1])
            head[0].markdown(f"### {title}")
            head[1].metric("Confidence", f"{confidence:.0%}")
            head[2].metric("Evidence score", f"{hypothesis.raw_score:.2f}")
            st.progress(min(max(confidence, 0.0), 1.0))

            if hypothesis.rationale:
                st.caption(hypothesis.rationale)

            if hypothesis.supporting:
                st.markdown("**Supporting evidence**")
                for evidence in hypothesis.supporting:
                    st.markdown(f"- ➕ `{evidence.weight:.2f}` {evidence.text}")
                    st.caption(render_citation(evidence.citation))

            if hypothesis.contradicting:
                st.markdown("**Contradicting evidence**")
                for evidence in hypothesis.contradicting:
                    st.markdown(f"- ➖ `{evidence.weight:.2f}` {evidence.text}")
                    st.caption(render_citation(evidence.citation))

    with st.expander("Reasoning trace (full audit log)"):
        st.code("\n".join(differential.reasoning_trace), language=None)


def render_comparison(case: PatientCase) -> None:
    """Run the two mandated baselines alongside the engine, side by side."""
    from rca.baselines import retrieval_only, single_prompt
    from rca.pipeline import run_rca

    runners = {
        "RCA engine": run_rca,
        "single_prompt": single_prompt.run,
        "retrieval_only": retrieval_only.run,
    }
    columns = st.columns(3)
    for column, (name, runner) in zip(columns, runners.items(), strict=True):
        with column:
            st.markdown(f"#### {name}")
            try:
                with st.spinner(f"Running {name}..."):
                    result = runner(case)
            except Exception as exc:  # noqa: BLE001
                st.error(f"{type(exc).__name__}: {exc}")
                continue
            top = result.top
            if result.abstained:
                st.warning("abstained")
            elif top:
                st.metric(top.cause, f"{(top.calibrated_confidence or 0):.0%} confidence")
            else:
                st.info("no hypothesis")


# --------------------------------------------------------------------------- #
# Case sources                                                                 #
# --------------------------------------------------------------------------- #
def load_selected_case(label: str, path: Path | None) -> PatientCase | None:
    if label == "Custom case":
        return st.session_state.get("custom_case")
    if path is None:
        return None
    from rca.pipeline import load_case

    return load_case(path)


def custom_case_form() -> PatientCase | None:
    st.markdown("Build a case by hand -- findings are checked against the ontology only at run time.")
    presentation = st.selectbox(
        "Presentation", PRESENTATIONS, format_func=lambda p: PRESENTATION_LABELS[p]
    )
    with st.expander(f"Candidate causes the engine may consider for {PRESENTATION_LABELS[presentation]}"):
        st.write(", ".join(ontology_causes(presentation)))

    col1, col2 = st.columns(2)
    age = col1.number_input("Age", min_value=0, max_value=120, value=60)
    sex = col2.selectbox("Sex", ["female", "male"])
    hpi = st.text_area(
        "History of present illness", height=100,
        placeholder="e.g. Three weeks of nausea and confusion, clinically euvolaemic on exam.",
    )
    pmh = st.text_input("Past medical history (comma-separated)")
    meds = st.text_input("Medications (comma-separated)")

    st.markdown("**Laboratory values**")
    import pandas as pd

    default_labs = pd.DataFrame(
        [{"name": "", "value": None, "unit": "", "reference_low": None, "reference_high": None}]
    )
    labs_df = st.data_editor(default_labs, num_rows="dynamic", width="stretch", key="labs_editor")

    if st.button("Use this case", type="primary"):
        labs = []
        for _, row in labs_df.iterrows():
            if not row.get("name") or row.get("value") is None:
                continue
            labs.append(
                LabValue(
                    name=str(row["name"]).strip().lower().replace(" ", "_"),
                    value=float(row["value"]),
                    unit=(str(row["unit"]) if row.get("unit") else None),
                    reference_low=(float(row["reference_low"]) if row.get("reference_low") not in (None, "") else None),
                    reference_high=(float(row["reference_high"]) if row.get("reference_high") not in (None, "") else None),
                )
            )
        case = PatientCase(
            case_id=f"custom_{int(time.time())}",
            presentation=presentation,
            demographics={"age": int(age), "sex": sex},
            hpi=hpi,
            pmh=[p.strip() for p in pmh.split(",") if p.strip()],
            medications=[m.strip() for m in meds.split(",") if m.strip()],
            labs=labs,
            provenance="demo:custom",
        )
        st.session_state["custom_case"] = case
        st.success(f"Case ready ({len(labs)} lab value(s)). Select it in the sidebar to run it.")
    return st.session_state.get("custom_case")


# --------------------------------------------------------------------------- #
# Layout                                                                       #
# --------------------------------------------------------------------------- #
st.title("AI-Driven Root-Cause Analysis -- Reasoning Transparency Demo")
st.caption(
    "DeepShift AI Summer Internship 2026 · Project 1 (Healthcare). Every run below "
    "calls the real LangGraph agent, the real knowledge base, and the real "
    "configured LLM -- nothing here is precomputed."
)
model_badge()
st.divider()

with st.sidebar:
    st.header("Case")
    library = load_case_library()
    source = st.radio("Source", [*library.keys(), "Custom case"])

    selected_path = None
    if source == "Custom case":
        pass  # handled in main area below
    else:
        paths = library.get(source, [])
        if not paths:
            st.info("No case files found for this source.")
        else:
            names = [p.stem for p in paths]
            chosen = st.selectbox("Case file", names)
            selected_path = paths[names.index(chosen)]

    st.divider()
    compare = st.checkbox(
        "Also run the two baselines (single_prompt, retrieval_only)",
        help="The brief's required comparison. Roughly triples the wait.",
    )
    run_clicked = st.button("Run analysis", type="primary", width="stretch")

if source == "Custom case":
    st.subheader("Build a custom case")
    case = custom_case_form()
    st.divider()
else:
    case = load_selected_case(source, selected_path)

if case is not None:
    st.subheader(f"Patient -- {case.case_id}  ({PRESENTATION_LABELS.get(case.presentation, case.presentation)})")
    render_case(case)
    if case.gold_root_cause:
        st.caption(f"Reference cause on file (hidden from the engine during reasoning): {case.gold_root_cause}")

if run_clicked:
    if case is None:
        st.warning("Select or build a case first.")
    else:
        from rca.pipeline import run_rca

        st.divider()
        st.subheader("Differential")
        try:
            with st.spinner("Running the agentic RCA loop (this calls a real LLM, be patient)..."):
                differential = run_rca(case)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Run failed: {type(exc).__name__}: {exc}")
        else:
            render_differential(differential)
            if case.gold_root_cause and differential.top:
                hit = differential.top.cause == case.gold_root_cause
                (st.success if hit else st.error)(
                    f"Top-1 vs reference: {'HIT' if hit else 'MISS'} "
                    f"({differential.top.cause} vs {case.gold_root_cause})"
                )

        if compare:
            st.divider()
            st.subheader("Baseline comparison")
            render_comparison(case)
