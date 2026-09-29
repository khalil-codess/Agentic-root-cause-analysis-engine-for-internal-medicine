"""Live consultation: enter a patient, answer the engine's questions, get a cause.

Three phases, in order:

    intake   -- you describe the patient
    consult  -- the engine asks what it needs; **you** answer
    result   -- the ranked cause, its evidence chain, and how it got there

You are the one answering. The engine starts from whatever you chose to tell it,
names its own uncertainty, and asks for the finding that would resolve it; you
supply that finding the way you would in front of a patient or a chart. It
re-reasons after every answer and commits only when it can ground a cause in the
knowledge base -- otherwise it says so and escalates, which is the behaviour the
abstention gate exists for.

Every run here calls the real LangGraph agent, the real Qdrant knowledge base and
the real configured model. Nothing is precomputed, and the reasoning it shows is
the trace it actually produced.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

import streamlit as st  # noqa: E402

from demo.trace_view import group_trace  # noqa: E402
from rca.schemas import LabValue, PatientCase, RankedDifferential  # noqa: E402

PRESENTATIONS = ("hyponatremia", "anaemia", "dyspnea")
PRESENTATION_LABELS = {
    "hyponatremia": "Hyponatraemia",
    "anaemia": "Anaemia",
    "dyspnea": "Unexplained dyspnoea",
}

st.set_page_config(
    page_title="Live consultation",
    page_icon=":material/stethoscope:",
    layout="centered",
)

ENGINE_AVATAR = ":material/stethoscope:"
CLINICIAN_AVATAR = ":material/person:"

# The three phases, in order, with what to call them on screen. Ordered so the
# stepper can tell done from current from still to come by index alone.
PHASE_ORDER = ("intake", "consult", "result")
PHASE_META = {
    "intake": ("Patient", ":material/assignment_ind:"),
    "consult": ("Consultation", ":material/forum:"),
    "result": ("Root cause", ":material/target:"),
}


# --------------------------------------------------------------------------- #
# State                                                                        #
# --------------------------------------------------------------------------- #
def init_state() -> None:
    """One place, so a half-initialised session cannot exist."""
    st.session_state.setdefault("phase", "intake")
    st.session_state.setdefault("case", None)
    st.session_state.setdefault("history", [])       # [(role, text)]
    st.session_state.setdefault("differential", None)
    st.session_state.setdefault("question", None)    # awaiting your answer
    st.session_state.setdefault("turns", 0)
    st.session_state.setdefault("seconds", None)
    st.session_state.setdefault("error", None)


def reset() -> None:
    for key in ("phase", "case", "history", "differential", "question",
                "turns", "seconds", "error"):
        st.session_state.pop(key, None)
    init_state()


init_state()


# --------------------------------------------------------------------------- #
# Engine                                                                       #
# --------------------------------------------------------------------------- #
def assess(case: PatientCase) -> None:
    """Run the engine over the case as it currently stands, and decide what next.

    Failures are caught and surfaced rather than raised: a provider hiccup
    mid-consultation should not discard a transcript the clinician has spent
    several answers building.
    """
    from eval.agentclinic_adapter import next_question
    from rca.pipeline import run_rca

    started = time.monotonic()
    try:
        differential = run_rca(case)
    except Exception as exc:  # noqa: BLE001 -- shown to the user, transcript kept
        st.session_state["error"] = f"{type(exc).__name__}: {exc}"
        return

    st.session_state["error"] = None
    st.session_state["differential"] = differential
    st.session_state["seconds"] = time.monotonic() - started

    if not differential.abstained:
        st.session_state["phase"] = "result"
        st.session_state["question"] = None
        return

    question = next_question(differential)
    asked = {text for role, text in st.session_state["history"] if role == "engine"}
    if question is None or question in asked:
        # A differential that did not move regenerates the same question, and
        # asking it twice cannot add information. Stop and say so instead.
        st.session_state["phase"] = "result"
        st.session_state["question"] = None
        return

    st.session_state["question"] = question
    st.session_state["history"].append(("engine", question))


def record_answer(answer: str) -> None:
    """Fold the clinician's answer into the case and re-reason."""
    case: PatientCase = st.session_state["case"]
    question = st.session_state["question"] or "(volunteered)"
    st.session_state["history"].append(("clinician", answer))
    st.session_state["turns"] += 1

    st.session_state["case"] = case.model_copy(
        update={
            "case_id": f"{case.case_id}_t{st.session_state['turns']}",
            "hpi": f"{case.hpi}\nAsked: {question}\nAnswer: {answer}",
        }
    )
    st.session_state["question"] = None
    assess(st.session_state["case"])


def add_lab(name: str, value: float, unit: str, low: float | None, high: float | None) -> None:
    """Add a result mid-consultation, as a structured value rather than prose.

    This matters more than it looks. The causal ontology is keyed on findings
    derived from `case.labs`, so a sodium typed into the chat as text reaches the
    model but never reaches the clinician-weighted edges. Entered here it does
    both.
    """
    case: PatientCase = st.session_state["case"]
    lab = LabValue(
        name=name.strip().lower().replace(" ", "_"),
        value=value, unit=unit or None,
        reference_low=low, reference_high=high,
    )
    st.session_state["case"] = case.model_copy(update={"labs": [*case.labs, lab]})
    # Counted like any other answer. Supplying a result *is* answering the
    # question the engine asked; leaving it out of the tally reported "after 0
    # answers from you" on a consultation the clinician had in fact driven.
    st.session_state["turns"] += 1
    st.session_state["history"].append(
        ("clinician", f"{lab.name.replace('_', ' ')} = {value}{' ' + unit if unit else ''}")
    )
    st.session_state["question"] = None
    assess(st.session_state["case"])


# --------------------------------------------------------------------------- #
# Rendering                                                                    #
# --------------------------------------------------------------------------- #
def stepper() -> None:
    """Where you are in the encounter: done, here, still to come.

    A consultation is a sequence, and without this the app gives no sense of
    progress -- the intake form and the result page look like unrelated screens
    rather than two ends of the same visit.
    """
    current = PHASE_ORDER.index(st.session_state["phase"])
    row = st.container(horizontal=True, vertical_alignment="center")
    for index, phase in enumerate(PHASE_ORDER):
        label, icon = PHASE_META[phase]
        if index < current:
            row.badge(label, icon=":material/check:", color="green")
        elif index == current:
            row.badge(f"**{label}**", icon=icon, color="primary")
        else:
            row.badge(label, icon=icon, color="gray")


#: The model banner that used to sit under the title was removed on request.
#: Note what that costs, because it is not nothing: a development backend and
#: the mandated model produce identical-looking output, and the screen no longer
#: distinguishes them. The signature is still stamped into every evaluation
#: report by `eval/run_eval.py`, and `require_mandated_model` still refuses to
#: produce reportable output on a development backend -- so the guarantee is
#: intact where numbers are published. It is only this screen that is now silent
#: about which model answered.


def render_reasoning(differential: RankedDifferential, seconds: float | None) -> None:
    """The engine's own trace, grouped into the steps it walked.

    A replay rather than a live stream, and labelled as one: the pipeline is
    synchronous and hands back the whole trace at once.
    """
    steps = group_trace(differential.reasoning_trace)
    if not steps:
        return
    took = f" in {seconds:.0f}s" if seconds else ""
    with st.status(f"Reasoned over {len(steps)} steps{took}", type="compact", state="complete"):
        for label, _icon, lines in steps:
            with st.status(label, type="step", state="complete"):
                for line in lines:
                    st.markdown(f":gray[{line}]")


def render_citation(citation: str | None) -> str:
    if not citation:
        return "*(no citation)*"
    if citation.endswith("]") and "[http" in citation:
        label, _, url = citation.rpartition("[")
        return f"[{label.strip()}]({url.rstrip(']')})"
    return citation


def render_evidence_block(title: str, icon: str, colour: str, items: list) -> None:
    """One side of the argument, headed by how much of it there is.

    Supporting and contradicting evidence used to run together as one list
    distinguished only by the sign on each badge, which made "three citations
    for, one against" something the reader had to work out by counting.
    """
    if not items:
        return
    st.markdown(f"**{title}** &nbsp; :{colour}-badge[{len(items)}]")
    for evidence in items:
        sign = "+" if colour == "green" else "-"
        st.markdown(f":{colour}-badge[{sign}{evidence.weight:.2f}] {evidence.text}")
        st.caption(render_citation(evidence.citation))


def render_cause(rank: int, hypothesis) -> None:
    confidence = hypothesis.calibrated_confidence or 0.0
    ruled_out = not hypothesis.supporting and hypothesis.contradicting

    with st.container(border=True):
        # Asymmetric: the argument gets the room, the number gets a narrow rail.
        # Equal columns gave a two-digit percentage the same width as a
        # paragraph of clinical reasoning.
        body, rail = st.columns([5, 2], gap="medium", vertical_alignment="top")

        body.markdown(f"#### {rank}. {hypothesis.cause}")
        if hypothesis.rationale:
            body.caption(hypothesis.rationale)

        if ruled_out:
            rail.badge("Ruled out", icon=":material/do_not_disturb_on:",
                       color="gray", width="stretch")
        else:
            rail.metric("Confidence", f"{confidence:.0%}")
        rail.progress(min(max(confidence, 0.0), 1.0))
        rail.caption(f"evidence score {hypothesis.raw_score:.2f}")

        st.space("small")
        render_evidence_block("Supports", ":material/add:", "green", hypothesis.supporting)
        if hypothesis.supporting and hypothesis.contradicting:
            st.space("small")
        render_evidence_block("Contradicts", ":material/remove:", "red",
                              hypothesis.contradicting)


def render_transcript() -> None:
    for role, text in st.session_state["history"]:
        avatar = ENGINE_AVATAR if role == "engine" else CLINICIAN_AVATAR
        st.chat_message("assistant" if role == "engine" else "user", avatar=avatar).write(text)


# --------------------------------------------------------------------------- #
# Phase 1 -- intake                                                            #
# --------------------------------------------------------------------------- #
def intake() -> None:
    st.subheader("The patient")
    st.caption(
        "Tell the engine as much or as little as you like. Whatever you leave out, "
        "it will ask for."
    )

    with st.form("intake"):
        presentation = st.selectbox(
            "Presenting problem", PRESENTATIONS,
            format_func=lambda p: PRESENTATION_LABELS[p],
        )
        row = st.container(horizontal=True)
        age = row.number_input("Age", min_value=0, max_value=120, value=64)
        sex = row.selectbox("Sex", ["female", "male"])

        hpi = st.text_area(
            "What is going on?", height=120,
            placeholder="Ten days of unsteadiness and two falls. A new blood-pressure "
                        "tablet was started three weeks ago. Dry mucous membranes, "
                        "postural drop 112/68 to 94/58.",
        )
        pmh = st.text_input("Past medical history", placeholder="hypertension, osteoarthritis")
        meds = st.text_input("Medications", placeholder="indapamide 2.5 mg daily")

        st.markdown("**Results already back** (optional -- you can add more later)")
        import pandas as pd

        labs_df = st.data_editor(
            pd.DataFrame([{"test": "", "value": None, "unit": "", "low": None, "high": None}]),
            num_rows="dynamic", width="stretch", key="intake_labs",
            column_config={
                "test": st.column_config.TextColumn("Test", help="e.g. sodium, urine osmolality"),
                "low": st.column_config.NumberColumn("Ref low"),
                "high": st.column_config.NumberColumn("Ref high"),
            },
        )

        submitted = st.form_submit_button(
            "Start the consultation", type="primary", icon=":material/play_arrow:",
        )

    if not submitted:
        return

    if not hpi.strip():
        st.warning("Describe what is going on first -- that is the engine's starting point.",
                   icon=":material/warning:")
        return

    labs = []
    for _, row_data in labs_df.iterrows():
        if not row_data.get("test") or row_data.get("value") is None:
            continue
        labs.append(
            LabValue(
                name=str(row_data["test"]).strip().lower().replace(" ", "_"),
                value=float(row_data["value"]),
                unit=str(row_data["unit"]) if row_data.get("unit") else None,
                reference_low=float(row_data["low"]) if row_data.get("low") not in (None, "") else None,
                reference_high=float(row_data["high"]) if row_data.get("high") not in (None, "") else None,
            )
        )

    case = PatientCase(
        case_id=f"live_{int(time.time())}",
        presentation=presentation,
        demographics={"age": int(age), "sex": sex},
        hpi=hpi.strip(),
        pmh=[p.strip() for p in pmh.split(",") if p.strip()],
        medications=[m.strip() for m in meds.split(",") if m.strip()],
        labs=labs,
        provenance="live consultation",
    )
    st.session_state["case"] = case
    st.session_state["phase"] = "consult"
    st.session_state["history"] = [("clinician", hpi.strip())]

    with st.spinner("Reading the case..."):
        assess(case)
    st.rerun()


# --------------------------------------------------------------------------- #
# Phase 2 -- consultation                                                      #
# --------------------------------------------------------------------------- #
def consultation() -> None:
    case: PatientCase = st.session_state["case"]

    header = st.container(horizontal=True, vertical_alignment="center")
    header.subheader("Consultation")
    header.badge(PRESENTATION_LABELS[case.presentation], icon=":material/labs:", color="blue")
    header.badge(f"{st.session_state['turns']} answered", icon=":material/forum:", color="gray")

    render_transcript()

    if st.session_state["error"]:
        st.error(st.session_state["error"], icon=":material/error:")
        if st.button("Try again", icon=":material/refresh:"):
            assess(st.session_state["case"])
            st.rerun()
        return

    differential = st.session_state["differential"]
    if differential is not None:
        with st.chat_message("assistant", avatar=ENGINE_AVATAR):
            render_reasoning(differential, st.session_state["seconds"])

    tools = st.container(horizontal=True)
    with tools.popover("Add a result", icon=":material/science:"):
        st.caption(
            "Entered here it reaches the causal ontology as well as the model. "
            "Typed into the chat as prose, it only reaches the model."
        )
        with st.form("add_lab", clear_on_submit=True):
            name = st.text_input("Test", placeholder="sodium")
            row = st.container(horizontal=True)
            value = row.number_input("Value", value=None, format="%.2f")
            unit = row.text_input("Unit", placeholder="mmol/L")
            ref = st.container(horizontal=True)
            low = ref.number_input("Ref low", value=None, format="%.2f")
            high = ref.number_input("Ref high", value=None, format="%.2f")
            if st.form_submit_button("Add", type="primary") and name and value is not None:
                add_lab(name, value, unit, low, high)
                st.rerun()

    if tools.button("Decide now", icon=":material/gavel:",
                    help="Stop asking and report on what it has."):
        st.session_state["phase"] = "result"
        st.rerun()

    if tools.button("Start over", icon=":material/restart_alt:"):
        reset()
        st.rerun()

    answer = st.chat_input(
        "Answer the question, or add anything else you know...",
        submit_mode="disable",
    )
    if answer:
        with st.spinner("Re-reasoning with your answer..."):
            record_answer(answer)
        st.rerun()


# --------------------------------------------------------------------------- #
# Phase 3 -- result                                                            #
# --------------------------------------------------------------------------- #
def result() -> None:
    differential: RankedDifferential | None = st.session_state["differential"]

    if differential is None:
        st.info("The engine never produced an assessment.", icon=":material/help:")
    elif differential.abstained:
        # The refusal gets the same visual weight as an answer would. Shrinking
        # it into a footnote would teach the reader that abstaining is a
        # degraded outcome, when it is the one the safety gate exists to produce.
        with st.container(border=True):
            st.badge("No cause could be grounded", icon=":material/pan_tool:",
                     color="orange", width="stretch")
            st.subheader("Escalating to a clinician", text_alignment="center")
            st.caption(
                differential.escalation_reason
                or "The engine will not commit on the evidence it could retrieve.",
                text_alignment="center",
            )
        st.caption(
            "This is the safety gate, not a failure: the engine refuses rather than "
            "guessing when nothing in the knowledge base supports a cause.",
            text_alignment="center",
        )
    elif differential.top:
        confidence = differential.top.calibrated_confidence or 0.0
        with st.container(border=True):
            st.caption("Most likely root cause", text_alignment="center")
            st.title(differential.top.cause, text_alignment="center")
            st.progress(min(max(confidence, 0.0), 1.0))

            figures = st.container(horizontal=True, horizontal_alignment="center")
            figures.metric("Confidence", f"{confidence:.0%}", width="content")
            figures.metric("Your answers", st.session_state["turns"], width="content")
            figures.metric(
                "Causes weighed", len(differential.hypotheses), width="content",
            )
            figures.metric(
                "Citations",
                sum(len(h.supporting) + len(h.contradicting)
                    for h in differential.hypotheses),
                width="content",
            )

    st.space("medium")

    if differential is not None and differential.hypotheses:
        st.subheader("Why", icon=":material/account_tree:")
        st.caption(
            "Every claim below points at a passage that was actually retrieved. "
            "A cause the engine could not ground was dropped; a cause it argued "
            "against is kept and marked, so you can see what was considered."
        )
        st.space("small")
        for rank, hypothesis in enumerate(differential.hypotheses, 1):
            render_cause(rank, hypothesis)
            st.space("small")
        render_reasoning(differential, st.session_state["seconds"])

    with st.expander("The case as the engine finally saw it", icon=":material/description:"):
        case: PatientCase = st.session_state["case"]
        st.write(case.hpi)
        if case.labs:
            st.markdown("**Results**")
            for lab in case.labs:
                st.markdown(f"- {lab.name.replace('_', ' ')}: {lab.value} {lab.unit or ''}")

    actions = st.container(horizontal=True)
    if actions.button("Keep asking", icon=":material/undo:",
                      help="Go back to the consultation and add more."):
        st.session_state["phase"] = "consult"
        st.rerun()
    if actions.button("New patient", type="primary", icon=":material/person_add:"):
        reset()
        st.rerun()


# --------------------------------------------------------------------------- #
# Page                                                                         #
# --------------------------------------------------------------------------- #
st.title("Live consultation", icon=":material/stethoscope:")
st.caption(
    "Describe the patient, answer what the engine asks, and it names the root "
    "cause -- with the evidence it used and the reasoning it followed."
)
st.space("small")
stepper()
st.space("medium")

PHASES = {"intake": intake, "consult": consultation, "result": result}
PHASES[st.session_state["phase"]]()
