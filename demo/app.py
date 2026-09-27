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
from demo.trace_view import group_trace  # noqa: E402
from rca.schemas import LabValue, PatientCase, RankedDifferential  # noqa: E402

PRESENTATIONS = ("hyponatremia", "anaemia", "dyspnea")
PRESENTATION_LABELS = {
    "hyponatremia": "Hyponatraemia",
    "anaemia": "Anaemia",
    "dyspnea": "Unexplained dyspnoea",
}

st.set_page_config(
    page_title="RCA -- reasoning transparency",
    page_icon=":material/stethoscope:",
    layout="wide",
)

# Avatars for the consultation. Material Symbols rather than emoji: the emoji
# stethoscope renders differently on every platform, and at chat-avatar size the
# difference is the whole glyph.
DOCTOR_AVATAR = ":material/stethoscope:"
PATIENT_AVATAR = ":material/person:"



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


def render_reasoning_steps(differential: RankedDifferential, *, seconds: float | None = None) -> None:
    """Replay the engine's trace as a collapsed step timeline.

    This is a replay, not a live stream, and the label says so rather than
    implying the steps are appearing as they happen: `run_rca` is synchronous and
    hands back the whole trace at once. Pretending otherwise in a demo whose
    subject is transparency would be a poor joke.
    """
    steps = group_trace(differential.reasoning_trace)
    if not steps:
        return

    took = f" in {seconds:.0f}s" if seconds else ""
    with st.status(f"Reasoned over {len(steps)} steps{took}", type="compact", state="complete"):
        for label, icon, lines in steps:
            with st.status(label, type="step", state="complete"):
                for line in lines:
                    st.markdown(f":gray[{line}]")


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


def render_decision(differential: RankedDifferential) -> None:
    """The commit/abstain verdict, as a badge rather than a coloured banner."""
    if differential.abstained:
        st.badge("Abstained -- escalating", icon=":material/pan_tool:", color="orange")
        if differential.escalation_reason:
            st.caption(differential.escalation_reason)
    else:
        st.badge("Committed", icon=":material/check_circle:", color="green")


def render_differential(
    differential: RankedDifferential,
    *,
    seconds: float | None = None,
    show_trace: bool = True,
) -> None:
    """`show_trace=False` where the caller has already shown this differential's
    timeline -- the automated consultation renders one per turn, so repeating the
    last one under the final differential would read as a second, separate run."""
    render_decision(differential)

    if not differential.hypotheses:
        # No st.info here: when the gate abstains for exactly this reason,
        # `render_decision` has already printed it as the escalation reason, and
        # saying it twice in two different styles reads as two separate findings.
        if not differential.abstained:
            st.info("No hypothesis survived citation grounding.",
                    icon=":material/filter_alt_off:")
        if show_trace:
            render_reasoning_steps(differential, seconds=seconds)
        return

    for rank, hypothesis in enumerate(differential.hypotheses, 1):
        confidence = hypothesis.calibrated_confidence or 0.0
        # A cause kept only to show it was considered and excluded -- see the
        # pruning rule: only causes with no grounded evidence at all are dropped.
        ruled_out = not hypothesis.supporting and hypothesis.contradicting

        with st.container(border=True):
            head = st.container(horizontal=True, vertical_alignment="center")
            head.markdown(f"#### {rank}. {hypothesis.cause}")
            if ruled_out:
                head.badge("Considered, ruled out", icon=":material/do_not_disturb_on:", color="gray")

            figures = st.container(horizontal=True)
            figures.metric("Calibrated confidence", f"{confidence:.0%}", width="content")
            figures.metric("Evidence score", f"{hypothesis.raw_score:.2f}", width="content")
            st.progress(min(max(confidence, 0.0), 1.0))

            if hypothesis.rationale:
                st.caption(hypothesis.rationale)

            for evidence in hypothesis.supporting:
                st.markdown(f":green-badge[+{evidence.weight:.2f}] {evidence.text}")
                st.caption(render_citation(evidence.citation))

            for evidence in hypothesis.contradicting:
                st.markdown(f":red-badge[-{evidence.weight:.2f}] {evidence.text}")
                st.caption(render_citation(evidence.citation))

    if show_trace:
        render_reasoning_steps(differential, seconds=seconds)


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

    st.chat_message("user", avatar=PATIENT_AVATAR).write(
        f"**Presenting complaint:** {known.hpi or '(none stated)'}"
    )
    st.caption(
        "The engine sees only this opening line and the demographics below -- "
        "labs and the rest of the history are withheld until it asks."
    )

    with st.chat_message("assistant", avatar=DOCTOR_AVATAR):
        started = time.monotonic()
        with st.spinner("Reviewing the presenting complaint..."):
            differential = run_rca(known)
        render_reasoning_steps(differential, seconds=time.monotonic() - started)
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
        st.chat_message("assistant", avatar=DOCTOR_AVATAR).write(
            f"**Question {turns + 1}:** {question}"
        )
        with st.chat_message("user", avatar=PATIENT_AVATAR):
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
        with st.chat_message("assistant", avatar=DOCTOR_AVATAR):
            started = time.monotonic()
            with st.spinner("Re-evaluating with the new information..."):
                differential = run_rca(known)
            render_reasoning_steps(differential, seconds=time.monotonic() - started)

    converged = not differential.abstained
    with st.chat_message("assistant", avatar=DOCTOR_AVATAR):
        if converged:
            top = differential.top.cause if differential.top else "?"
            st.badge(
                f"Confident enough to commit: {top}",
                icon=":material/check_circle:", color="green",
            )
        else:
            st.badge(
                f"Still cannot commit after {turns} question(s)",
                icon=":material/pan_tool:", color="orange",
            )
            reason = differential.escalation_reason or "Escalating to the clinician."
            if stop_reason:
                reason += f" Stopped early: {stop_reason}."
            st.caption(reason)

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
    render_differential(differential, show_trace=False)
    if full_case.gold_root_cause:
        hit = final_top == full_case.gold_root_cause
        st.badge(
            f"vs reference: {'HIT' if hit else 'MISS'} "
            f"({final_top} vs {full_case.gold_root_cause})",
            icon=":material/check:" if hit else ":material/close:",
            color="green" if hit else "red",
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
    secs_key = _chat_key("secs", full_case.case_id)
    keys = (history_key, case_key, actor_key, diff_key, diff_at_key, turns_key,
            stuck_key, secs_key)

    if history_key not in st.session_state:
        opening = opening_case(full_case)
        st.session_state[history_key] = [("patient", opening.hpi or "(no opening complaint on file)")]
        st.session_state[case_key] = opening
        st.session_state[actor_key] = PatientActor(full_case)
        st.session_state[diff_key] = None
        st.session_state[diff_at_key] = 0
        st.session_state[turns_key] = 0
        st.session_state[stuck_key] = False
        st.session_state[secs_key] = None

    def _record(role: str, text: str) -> None:
        st.session_state[history_key].append((role, text))

    def _assess(case: PatientCase, spinner: str) -> RankedDifferential:
        """Re-run the engine and remember how much of the transcript it had seen,
        so a later interjection can be detected as making the assessment stale."""
        started = time.monotonic()
        with st.spinner(spinner):
            differential = run_rca(case)
        st.session_state[diff_key] = differential
        st.session_state[diff_at_key] = len(st.session_state[history_key])
        st.session_state[secs_key] = time.monotonic() - started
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
        avatar = PATIENT_AVATAR if role == "patient" else DOCTOR_AVATAR
        st.chat_message(role, avatar=avatar).write(text)

    # Openers for someone meeting the app cold. They vanish once the clinician
    # has asked anything, so they are onboarding rather than permanent chrome.
    asked_anything = any(role == "doctor" for role, _ in st.session_state[history_key])
    suggestion = None
    if not asked_anything:
        SUGGESTIONS = {
            ":blue[:material/science:] Bloods": "What blood tests have you had, and what did they show?",
            ":blue[:material/medication:] Medication": "What medications are you taking at the moment?",
            ":blue[:material/history:] History": "Do you have any medical conditions or past illnesses?",
            ":blue[:material/monitor_heart:] Onset": "When did this start, and how has it changed since?",
        }
        picked = st.pills(
            "Suggested openers", list(SUGGESTIONS), label_visibility="collapsed",
        )
        if picked:
            suggestion = SUGGESTIONS[picked]

    # `submit_mode="disable"` because a question sent mid-assessment would be
    # folded into a case the engine is already reasoning about, and the answer
    # would silently apply to the wrong turn.
    prompt = suggestion or st.chat_input(
        "Ask the patient something yourself...", submit_mode="disable",
    )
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

    status = st.container(horizontal=True, vertical_alignment="center")
    if committed:
        top = differential.top.cause if differential.top else "(none)"
        status.badge(
            f"Committed after {turns} question(s): {top}",
            icon=":material/check_circle:", color="green",
        )
    elif halted:
        status.badge(
            f"Still will not commit after {turns} question(s)",
            icon=":material/pan_tool:", color="orange",
        )
        reason = (differential.escalation_reason if differential else None) or "Escalating to the clinician."
        if st.session_state[stuck_key]:
            reason += " It has also run out of questions it knows how to ask."
        st.caption(reason)
    else:
        label = (
            "Assess the case"
            if differential is None or stale
            else "Ask the next question"
        )
        controls = st.container(horizontal=True)
        if controls.button(label, type="primary", icon=":material/play_arrow:"):
            _advance()
            st.rerun()
        if controls.button("Run to a decision", icon=":material/fast_forward:"):
            while _advance() in {"assessed", "asked"}:
                pass
            st.rerun()
        controls.badge(
            f"{turns}/{max_turns} questions used", icon=":material/help:", color="gray",
        )

    if st.button("Reset conversation", icon=":material/restart_alt:"):
        for key in keys:
            st.session_state.pop(key, None)
        st.rerun()

    if differential is not None:
        st.subheader("Final differential" if committed else "Current differential (interim)")
        if stale:
            st.info(
                "This assessment predates your last question -- advance one step to "
                "fold the new information in.",
                icon=":material/update:",
            )
        render_differential(differential, seconds=st.session_state.get(secs_key))
        if full_case.gold_root_cause and differential.top:
            hit = differential.top.cause == full_case.gold_root_cause
            st.badge(
                f"vs reference: {'HIT' if hit else 'MISS'} "
                f"({differential.top.cause} vs {full_case.gold_root_cause})",
                icon=":material/check:" if hit else ":material/close:",
                color="green" if hit else "red",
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

MODES = {
    "Live consultation": ":material/forum:",
    "Automated consultation": ":material/smart_toy:",
    "Static analysis": ":material/description:",
}

with st.sidebar:
    st.subheader("Mode")
    mode = st.radio(
        "Interaction",
        list(MODES),
        format_func=lambda name: f"{MODES[name]} {name}",
        label_visibility="collapsed",
        help=(
            "Live: **you** question a simulated patient and ask the engine to "
            "reassess whenever you like. Automated: the engine drives the whole "
            "OSCE-style consultation itself (docs/architecture.md §4.12). Static: "
            "hand the engine the complete case at once."
        ),
    )
    is_interactive_mode = mode.startswith("Live")
    is_auto_chat_mode = mode.startswith("Automated")

    st.subheader("Case")
    library = load_case_library()
    source = st.radio("Source", [*library.keys(), "Custom case"], label_visibility="collapsed")

    selected_path = None
    if source == "Custom case":
        pass  # handled in main area below
    else:
        paths = library.get(source, [])
        if not paths:
            st.info("No case files found for this source.", icon=":material/folder_off:")
        else:
            names = [p.stem for p in paths]
            chosen = st.selectbox("Case file", names)
            selected_path = paths[names.index(chosen)]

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
        run_clicked = st.button(
            "Start consultation", type="primary", icon=":material/play_arrow:", width="stretch",
        )
    else:
        compare = st.checkbox(
            "Also run the two baselines",
            help="single_prompt and retrieval_only -- the brief's required "
                 "comparison. Roughly triples the wait.",
        )
        run_clicked = st.button(
            "Run analysis", type="primary", icon=":material/play_arrow:", width="stretch",
        )

if source == "Custom case":
    st.subheader("Build a custom case")
    case = custom_case_form()
else:
    case = load_selected_case(source, selected_path)

if case is not None:
    header = st.container(horizontal=True, vertical_alignment="center")
    header.subheader(f"Patient · {case.case_id}")
    header.badge(
        PRESENTATION_LABELS.get(case.presentation, case.presentation),
        icon=":material/labs:", color="blue",
    )
    if case.gold_root_cause:
        header.badge(
            f"reference: {case.gold_root_cause}",
            icon=":material/visibility_off:", color="gray",
        )
        header.caption("hidden from the engine while it reasons")
    render_case(case)

if is_interactive_mode:
    if case is None:
        st.info(
            "Select or build a case in the sidebar to start the consultation.",
            icon=":material/arrow_back:",
        )
    else:
        st.subheader("Consultation")
        try:
            render_interactive_chat(case, max_turns)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Consultation failed: {type(exc).__name__}: {exc}", icon=":material/error:")

if run_clicked:
    if case is None:
        st.warning("Select or build a case first.", icon=":material/warning:")
    elif is_auto_chat_mode:
        st.subheader("Consultation")
        try:
            render_consultation_chat(case, max_turns)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Consultation failed: {type(exc).__name__}: {exc}", icon=":material/error:")
    else:
        from rca.pipeline import run_rca

        st.subheader("Differential")
        try:
            started = time.monotonic()
            with st.spinner("Running the agentic loop against the real LLM and knowledge base..."):
                differential = run_rca(case)
            elapsed = time.monotonic() - started
        except Exception as exc:  # noqa: BLE001
            st.error(f"Run failed: {type(exc).__name__}: {exc}", icon=":material/error:")
        else:
            render_differential(differential, seconds=elapsed)
            if case.gold_root_cause and differential.top:
                hit = differential.top.cause == case.gold_root_cause
                st.badge(
                    f"vs reference: {'HIT' if hit else 'MISS'} "
                    f"({differential.top.cause} vs {case.gold_root_cause})",
                    icon=":material/check:" if hit else ":material/close:",
                    color="green" if hit else "red",
                )

        if compare:
            st.subheader("Baseline comparison")
            render_comparison(case)
