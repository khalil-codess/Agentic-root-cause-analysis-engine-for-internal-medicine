"""Central configuration (pydantic-settings). Reads from environment / .env.

Import `settings` everywhere rather than reading os.environ directly, so the
model id, effort, abstention thresholds and paths have a single source of truth.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="", extra="ignore")

    # --- Reasoning model ---
    # The brief mandates Claude Opus 4.x, and headline metrics must come from it.
    # Other providers exist so the LLM-dependent modules can be built and debugged
    # at zero cost; `eval/run_eval.py` records which provider produced each report
    # so development runs can never be mistaken for the mandated ones.
    llm_provider: str = Field(default="anthropic", alias="LLM_PROVIDER")  # anthropic|google|ollama

    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    model: str = "claude-opus-4-8"
    effort: str = "high"  # low | medium | high | xhigh | max
    thinking: str = "adaptive"  # adaptive | disabled
    max_tokens: int = 16000

    # --- Alternative providers (development only) ---
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    google_model: str = Field(default="gemini-3.6-flash", alias="GOOGLE_MODEL")
    ollama_host: str = Field(default="http://localhost:11434", alias="OLLAMA_HOST")
    ollama_model: str = Field(default="alibayram/medgemma:4b", alias="OLLAMA_MODEL")

    # How long a single model call may take before it is abandoned and retried.
    # Without a ceiling a hung request stalls forever: the retry policy in
    # `llm/providers.py` reacts to *errors*, and a socket that never answers
    # raises nothing. Measured: one corpus-build call blocked for minutes with
    # flat CPU and an open connection, holding up a 16-step run behind it.
    # Generous enough for a long extraction, short enough that a stall surfaces
    # as a retryable timeout instead of silence.
    request_timeout_s: int = Field(default=180, alias="REQUEST_TIMEOUT_S")

    # `mandated_provider` used to live here, testing only `llm_provider ==
    # "anthropic"`. It was removed rather than fixed: the brief mandates Claude
    # Opus 4.x specifically, so the question cannot be answered from the provider
    # alone, and a second definition of "mandated" sitting next to the real one in
    # `ModelSignature.is_mandated` is how the two drifted apart in the first place.
    # Ask `rca.llm.client.model_signature().is_mandated`.

    # --- Retrieval (BGE-M3 + Qdrant) ---
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_api_key: str = Field(default="", alias="QDRANT_API_KEY")
    # If set, use an embedded on-disk Qdrant at this path (no server / no Docker).
    # Same qdrant-client, same engine; takes precedence over qdrant_url. e.g. "./qdrant_storage".
    qdrant_path: str = Field(default="", alias="QDRANT_PATH")
    qdrant_collection: str = "rca_kb"
    embedding_model: str = "BAAI/bge-m3"
    retrieval_k: int = 8

    # --- Knowledge / ontology ---
    umls_api_key: str = Field(default="", alias="UMLS_API_KEY")

    # --- Calibration ---
    # Verbalized confidence is part of the mandated stack, so it is on by default.
    # Disable it for cheap development runs: it costs one extra model call per case.
    use_verbalized_confidence: bool = Field(default=True, alias="USE_VERBALIZED_CONFIDENCE")

    # --- Abstention / calibration thresholds ---
    abstain_top_margin: float = 0.10  # defer if p(top1) - p(top2) < margin
    abstain_min_evidence: float = 0.15  # defer if aggregated top evidence < floor
    conformal_alpha: float = 0.10  # target coverage = 1 - alpha
    conformal_max_set_size: int = 4  # defer if prediction set is larger than this

    # --- Reproducibility ---
    seed: int = Field(default=42, alias="RCA_SEED")

    # --- Paths ---
    data_dir: Path = REPO_ROOT / "data"
    kb_sources_dir: Path = REPO_ROOT / "data" / "kb_sources"
    eval_cases_dir: Path = REPO_ROOT / "data" / "eval_cases"
    ontology_path: Path = REPO_ROOT / "data" / "ontology.gpickle"
    presentations_config: Path = REPO_ROOT / "config" / "presentations.yaml"


settings = Settings()
