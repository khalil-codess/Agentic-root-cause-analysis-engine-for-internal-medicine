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
| Knowledge / ontology | UMLS + SNOMED CT + RxNorm |
| Calibration / abstention | Conformal prediction + verbalized confidence |
| Evaluation | AgentClinic + custom clinician rubric |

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
python -m rca.pipeline --case data/eval_cases/example_hyponatremia.json
python eval/run_eval.py                 # RCA vs baselines: top-k, ECE/Brier, coverage-risk
pytest                                  # unit tests (LLM/Qdrant mocked)
```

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

See `docs/architecture.md`. Metrics reported in the write-up come **only** from physician-curated
cases in `data/eval_cases/`; synthetic data is used for coverage, balance, and stress-testing only.

## Reproducibility

Seeds are fixed via `RCA_SEED` (`config/settings.py`); experiments are logged; the environment is
pinned in `pyproject.toml`.
