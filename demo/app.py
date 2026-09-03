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


def render_consultation_chat(full_case: PatientCase, max_turns: int) -> None:
    """Live OSCE-style chat: the engine asks, a simulated patient answers, until
    the engine commits or the turn budget runs out.

    Mirrors `eval/agentclinic_adapter.consult()` exactly (same opening_case,
    next_question, PatientActor, same hpi-update string, same stopping rule) so
    behaviour here matches the tested consultation protocol -- the loop is
    inlined rather than calling consult() as a black box only so each turn can
    render to the page as it happens instead of appearing all at once at the end.
    """
    from eval.agentclinic_adapter import PatientActor, next_question, opening_case
    from rca.pipeline import run_rca

    actor = PatientActor(full_case)
    known = opening_case(full_case)

    st.chat_message("user", avatar="\U0001f9d1").write(
        f"**Presenting complaint:** {known.hpi or '(none stated)'}"
    )
    st.caption(
        "The engine sees only this opening line and the demographics below -- "
        "labs and the rest of the history are withheld until it asks."
    )

    with st.chat_message("assistant", avatar="\U0001fa7a"):
        with st.spinner("Reviewing the presenting complaint..."):
            differential = run_rca(known)
    opening_top = differential.top.cause if differential.top else None
    opening_confidence = (differential.top.calibrated_confidence or 0.0) if differential.top else 0.0

    turns = 0
    asked: list[str] = []
    stop_reason = None
    while differential.abstained and turns < max_turns:
        question = next_question(differential)
        if question is None:
            stop_reason = "it has nothing further it knows how to ask"
            break
        if question in asked:
            stop_reason = "it has started repeating itself, so asking again cannot inform"
            break
        asked.append(question)
        st.chat_message("assistant", avatar="\U0001fa7a").write(
            f"**Question {turns + 1}:** {question}"
        )
        with st.chat_message("user", avatar="\U0001f9d1"):
            with st.spinner("Patient is answering..."):
                answer = actor.answer(question)
            st.write(answer)
        turns += 1

        known = known.model_copy(
            update={
                "case_id": f"{full_case.case_id}_turn{turns}",
                "hpi": f"{known.hpi}\nDoctor asked: {question}\nPatient: {answer}",
            }
        )
        with st.chat_message("assistant", avatar="\U0001fa7a"):
            with st.spinner("Re-evaluating with the new information..."):
                differential = run_rca(known)

    converged = not differential.abstained
    with st.chat_message("assistant", avatar="\U0001fa7a"):
        if converged:
            top = differential.top.cause if differential.top else "?"
            st.write(f"**I'm confident enough to commit: {top}.**")
        else:
            st.write(
                f"**I still can't commit after {turns} question(s).** "
                f"{differential.escalation_reason or 'Escalating to the clinician.'}"
                + (f"  \nStopped early: {stop_reason}." if stop_reason else "")
            )

    st.divider()
    cols = st.columns(3)
    cols[0].metric("Questions asked", turns)
    cols[1].metric(
        "Initial impression",
        opening_top or "No hypothesis yet",
        (
            f"{opening_confidence:.0%} confidence"
            if opening_top
            else "opening complaint alone wasn't enough to ground one"
        ),
    )
    final_top = differential.top.cause if differential.top else "(none)"
    final_confidence = (differential.top.calibrated_confidence or 0.0) if differential.top else 0.0
    cols[2].metric(
        "Final impression",
        final_top,
        f"{final_confidence:.0%} confidence  ({'converged' if converged else 'deferred'})",
    )

    st.subheader("Final differential (full detail)")
    render_differential(differential)
    if full_case.gold_root_cause:
        hit = final_top == full_case.gold_root_cause
        (st.success if hit else st.error)(
            f"Top-1 vs reference: {'HIT' if hit else 'MISS'} ({final_top} vs {full_case.gold_root_cause})"
        )


def _chat_key(name: str, case_id: str) -> str:
    return f"chat_{name}_{case_id}"


def render_record_scope(case: PatientCase) -> None:
    """What this patient actually has answers for.

    The actor answers strictly from the record and refuses rather than inventing a
    finding, so a question about anything the record is silent on comes back as a
    refusal. That is the actor working correctly, but it reads as a broken chatbot
    unless the asker can see where the record stops.
    """
    sections = [
        ("Investigations", [lab.name.replace("_", " ") for lab in case.labs]),
        ("Past history", list(case.pmh)),
        ("Medications", list(case.medications)),
        ("Comorbidities", list(case.comorbidities)),
    ]
    with st.expander("What this patient has answers for -- read before asking"):
        st.caption(
            "The patient answers only from the record and never invents a finding, "
            "not even a reassuring one. Ask outside this list and you will get "
            "\"nobody has asked me about that\" -- that is the safeguard working, "
            "not a failure."
        )
        st.markdown(f"**Symptoms and examination**  \n{case.hpi or '--'}")
        for title, items in sections:
            if items:
                st.markdown(f"**{title}**  \n{', '.join(items)}")


def render_interactive_chat(full_case: PatientCase, max_turns: int) -> None:
    """A live, step-by-step consultation between the engine and a simulated patient.

    The patient opens with the presenting complaint; the engine then asks whatever
    it needs to resolve its own uncertainty, the patient answers, and the loop runs
    on until the engine commits to a root cause or spends its turn budget.

    `render_consultation_chat` runs that same protocol inside a single script
    execution and hands back a finished transcript. This one advances one visible
    step per interaction and keeps the conversation in session state, so it can be
    watched turn by turn -- and so the user can interject their own question at any
    point without discarding what came before.
    """
    from eval.agentclinic_adapter import PatientActor, next_question, opening_case
    from rca.pipeline import run_rca

    history_key = _chat_key("history", full_case.case_id)
    case_key = _chat_key("case", full_case.case_id)
    actor_key = _chat_key("actor", full_case.case_id)
    diff_key = _chat_key("diff", full_case.case_id)
    diff_at_key = _chat_key("diff_at", full_case.case_id)
    turns_key = _chat_key("turns", full_case.case_id)
    stuck_key = _chat_key("stuck", full_case.case_id)
    keys = (history_key, case_key, actor_key, diff_key, diff_at_key, turns_key, stuck_key)

    if history_key not in st.session_state:
        opening = opening_case(full_case)
        st.session_state[history_key] = [("patient", opening.hpi or "(no opening complaint on file)")]
        st.session_state[case_key] = opening
        st.session_state[actor_key] = PatientActor(full_case)
        st.session_state[diff_key] = None
        st.session_state[diff_at_key] = 0
        st.session_state[turns_key] = 0
        st.session_state[stuck_key] = False

    def _record(role: str, text: str) -> None:
        st.session_state[history_key].append((role, text))

    def _assess(case: PatientCase, spinner: str) -> RankedDifferential:
        """Re-run the engine and remember how much of the transcript it had seen,
        so a later interjection can be detected as making the assessment stale."""
        with st.spinner(spinner):
            differential = run_rca(case)
        st.session_state[diff_key] = differential
        st.session_state[diff_at_key] = len(st.session_state[history_key])
        return differential

    def _is_stale() -> bool:
        return st.session_state[diff_at_key] < len(st.session_state[history_key])

    def _advance() -> str:
        """One visible step -> assessed | asked | committed | stuck | exhausted."""
        st.session_state[stuck_key] = False
        case: PatientCase = st.session_state[case_key]
        differential = st.session_state[diff_key]

        # Nothing assessed yet, or the user has spoken since the last assessment.
        if differential is None or _is_stale():
            differential = _assess(case, "Engine is reviewing the conversation so far...")
            return "committed" if not differential.abstained else "assessed"

        if not differential.abstained:
            return "committed"
        if st.session_state[turns_key] >= max_turns:
            return "exhausted"

        question = next_question(differential)
        already_asked = {text for role, text in st.session_state[history_key] if role == "doctor"}
        if question is None or question in already_asked:
            # `next_question` derives from the differential's "what would change my
            # mind" caveat, so a differential that did not move produces the same
            # question again. Re-asking it cannot add information -- it would just
            # burn the turn budget -- so treat a repeat as having nothing left to ask.
            st.session_state[stuck_key] = True
            return "stuck"

        _record("doctor", question)
        actor: PatientActor = st.session_state[actor_key]
        with st.spinner("Patient is answering..."):
            answer = actor.answer(question)
        _record("patient", answer)

        turns = st.session_state[turns_key] + 1
        st.session_state[turns_key] = turns
        updated = case.model_copy(
            update={
                "case_id": f"{full_case.case_id}_turn{turns}",
                "hpi": f"{case.hpi}\nDoctor asked: {question}\nPatient: {answer}",
            }
        )
        st.session_state[case_key] = updated
        _assess(updated, "Engine is re-evaluating with the new information...")
        return "asked"

    st.caption(
        "The patient opens with the presenting complaint only -- the labs and the "
        "rest of the history stay hidden until somebody asks for them. The engine "
        "then asks what it needs to resolve its own uncertainty, and you can "
        "interject a question of your own at any point."
    )
    render_record_scope(full_case)

    for role, text in st.session_state[history_key]:
        avatar = "\U0001f9d1" if role == "patient" else "\U0001fa7a"
        st.chat_message(role, avatar=avatar).write(text)

    prompt = st.chat_input("Ask the patient something yourself (optional)...")
    if prompt:
        _record("doctor", prompt)
        actor: PatientActor = st.session_state[actor_key]
        with st.spinner("Patient is answering..."):
            answer = actor.answer(prompt)
        _record("patient", answer)
        case: PatientCase = st.session_state[case_key]
        st.session_state[case_key] = case.model_copy(
            update={
                "case_id": f"{full_case.case_id}_q{len(st.session_state[history_key])}",
                "hpi": f"{case.hpi}\nDoctor asked: {prompt}\nPatient: {answer}",
            }
        )
        st.rerun()

    differential = st.session_state[diff_key]
    turns = st.session_state[turns_key]
    stale = differential is not None and _is_stale()
    committed = differential is not None and not differential.abstained and not stale
    halted = not committed and not stale and (turns >= max_turns or st.session_state[stuck_key])

    st.divider()
    if committed:
        top = differential.top.cause if differential.top else "(none)"
        st.success(f"**The engine has committed after {turns} question(s): {top}.**")
    elif halted:
        reason = (differential.escalation_reason if differential else None) or "Escalating to the clinician."
        st.warning(
            f"**The engine still will not commit after {turns} question(s).** {reason}"
            + ("  \nIt has also run out of questions it knows how to ask." if st.session_state[stuck_key] else "")
        )
    else:
        label = (
            "Let the engine assess the case"
            if differential is None or stale
            else "Let the engine ask its next question"
        )
        step_cols = st.columns(2)
        if step_cols[0].button(label, type="primary", width="stretch"):
            _advance()
            st.rerun()
        if step_cols[1].button("Run to a decision", width="stretch"):
            while _advance() in {"assessed", "asked"}:
                pass
            st.rerun()

    if st.button("Reset conversation"):
        for key in keys:
            st.session_state.pop(key, None)
        st.rerun()

    if differential is not None:
        st.subheader("Final differential" if committed else "Current differential (interim)")
        if stale:
            st.info(
                "This assessment predates your last question -- advance one step to "
                "fold the new information in."
            )
        render_differential(differential)
        if full_case.gold_root_cause and differential.top:
            hit = differential.top.cause == full_case.gold_root_cause
            (st.success if hit else st.error)(
                f"Top-1 vs reference: {'HIT' if hit else 'MISS'} "
                f"({differential.top.cause} vs {full_case.gold_root_cause})"
            )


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
    st.header("Mode")
    mode = st.radio(
        "Interaction",
        [
            "Static analysis",
            "Interactive chat (you ask the patient)",
            "Automated consultation (engine asks)",
        ],
        help=(
            "Static: hand the engine the whole case at once. Interactive: YOU "
            "type questions to a simulated patient and check the engine's "
            "assessment whenever you like. Automated: the engine drives the "
            "whole OSCE-style consultation itself (see docs/architecture.md §4.12)."
        ),
    )
    is_interactive_mode = mode.startswith("Interactive")
    is_auto_chat_mode = mode.startswith("Automated")

    st.divider()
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
    compare = False
    max_turns = None
    run_clicked = False
    if is_interactive_mode:
        max_turns = st.slider(
            "Max questions the engine may ask", min_value=1, max_value=8, value=4,
            help="A cost ceiling: each question costs one patient call plus one full engine re-run.",
        )
        st.caption("Pick a case, then step through the consultation below.")
    elif is_auto_chat_mode:
        max_turns = st.slider(
            "Max questions before escalating", min_value=1, max_value=6, value=3,
            help="Each question costs one more model call for the doctor and one for the patient.",
        )
        run_clicked = st.button("Start consultation", type="primary", width="stretch")
    else:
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

if is_interactive_mode:
    if case is None:
        st.info("Select or build a case in the sidebar to start chatting.")
    else:
        st.divider()
        st.subheader("Consultation")
        try:
            render_interactive_chat(case, max_turns)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Consultation failed: {type(exc).__name__}: {exc}")

if run_clicked:
    if case is None:
        st.warning("Select or build a case first.")
    elif is_auto_chat_mode:
        st.divider()
        st.subheader("Consultation")
        try:
            render_consultation_chat(case, max_turns)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Consultation failed: {type(exc).__name__}: {exc}")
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
