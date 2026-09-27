# RCA — AI-Driven Root-Cause Analysis for Internal Medicine

Agentic root-cause-analysis (RCA) engine that turns a structured patient picture (symptoms, labs,
history, comorbidities) into a **transparent, ranked differential of root causes** — every hypothesis
tied to its supporting and contradicting evidence, with inline citations to a vetted knowledge base,
a **calibrated confidence**, and an **abstain/escalate** safety gate.

DeepShift AI · AI Summer Internship 2026 · Project 1 (Healthcare).

## Scope

Three target presentations (fixed with the collaborating physician):
**hyponatraemia**, **anaemia**, **unexplained dyspnoea**.

## Mandated stack

| Layer | Tool |
|---|---|
| Agent orchestration | LangGraph (state machine, persisted inspectable state) |
| Reasoning model | Claude Opus 4.x — `claude-opus-4-8` (adaptive thinking, effort=high) |
| Retrieval | BGE-M3 (dense+sparse) + Qdrant |
| Knowledge / ontology | UMLS + SNOMED CT (**RxNorm not used** — see below) |
| Calibration / abstention | Conformal prediction + verbalized confidence |
| Evaluation | AgentClinic + custom clinician rubric |

**RxNorm — declared deviation.** The brief lists RxNorm; this project does not use
it. All 17 curated causes are diseases, so there is no drug concept to normalise,
and `ontology/umls.py` can query RxNorm (`--sabs RXNORM`) but never needs to.
Claiming an unused vocabulary in a stack table is the kind of thing this project
otherwise refuses to do, so it is struck rather than left standing.

Medications are still used, via drug **classes** rather than a vocabulary:
`ontology/findings.py` maps `PatientCase.medications` onto `finding:diuretic_use`,
which carries a clinician-weighted edge to hypovolaemic hyponatraemia. That edge
was previously unreachable — the field was read into the prompt but never onto a
finding. Modelling individual drugs as ontology nodes would need new causal edges,
and every edge weight in this ontology is clinician-assigned, so that is blocked
on review rather than on code.

## Setup

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows PowerShell
pip install -e ".[dev]"
copy .env.example .env                                # then fill in keys
docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
```

## Build & run

```bash
python scripts/build_ontology.py        # findings/causes graph for the 3 presentations
python scripts/build_kb.py              # ingest -> BGE-M3 embed -> Qdrant (idempotent, seeded)
python scripts/run_rca.py data/eval_cases/demo_hyponatremia.json
python eval/run_eval.py                 # RCA vs baselines: top-k, ECE/Brier, coverage-risk
python eval/run_eval.py --sequential 5  # ...plus the AgentClinic consultation protocol
pytest                                  # unit tests (LLM/Qdrant mocked)
```

`run_rca.py` is the entry point; `rca.pipeline` is a library module and has no
`__main__`. `--sequential N` is billed separately because one consultation costs
up to five engine runs.

## Live demo (reasoning-transparency)

```bash
pip install -e ".[demo]"
streamlit run demo/app.py
```

A Streamlit UI over the real pipeline — pick a real case (evaluation demo, PMC case
report, or synthetic vignette) or build one by hand, then run it live against the
configured LLM and Qdrant. Nothing is precomputed: citations, confidence, the
abstention decision, and the full reasoning trace all come from an actual run. The
model badge mirrors `eval/run_eval.py`'s integrity guard — a development backend is
flagged, exactly as in the written evaluation reports.

## Repository layout

See `docs/architecture.md`.

**Where the reported metrics come from.** The brief reserves headline metrics for
physician co-curated cases. Only one such case exists (`data/eval_cases/`), so the
reported numbers come instead from `data/case_reports/` — published open-access PMC
case reports, where the diagnosis is the one the treating clinicians reached and was
peer-reviewed. This is a documented substitution, not the brief's original plan, and
it carries a **publication bias**: case reports are published *because* they are
unusual. Synthetic vignettes (`data/synthetic/`) are used for coverage, balance and
stress-testing only — never for reported metrics, because a vignette generated from
the ontology and judged by an engine reasoning with that same ontology is circular.

## Reproducibility

Seeds are fixed via `RCA_SEED` (`config/settings.py`); experiments are logged; the environment is
pinned in `pyproject.toml`.
