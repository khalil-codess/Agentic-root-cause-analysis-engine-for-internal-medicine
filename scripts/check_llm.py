"""Check the configured LLM backend end to end, before spending a run on it.

    python scripts/check_llm.py                 # uses LLM_PROVIDER from .env
    python scripts/check_llm.py --provider google --list-models

Verifies three things in order: the key is accepted, plain completion works, and
**structured output honours the schema** -- that last one is what the whole agent
depends on, and it is the part that differs most between providers.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from config.settings import settings  # noqa: E402
from rca.llm import client  # noqa: E402
from rca.llm.providers import PROVIDERS, get_provider  # noqa: E402

PROBE_SCHEMA = {
    "type": "object",
    "properties": {
        "causes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "polarity": {"type": "string", "enum": ["supports", "contradicts"]},
                    "weight": {"type": "number"},
                },
                "required": ["name", "polarity", "weight"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["causes"],
    "additionalProperties": False,
}


def list_google_models() -> int:
    from google import genai

    if not settings.google_api_key:
        print("GOOGLE_API_KEY is not set.", file=sys.stderr)
        return 1
    # The client must be held in a variable: chaining `genai.Client(...).models.list()`
    # leaves it unreferenced once the attribute lookup completes, and garbage
    # collection closes its transport before the request goes out.
    google = genai.Client(api_key=settings.google_api_key)
    print("Models available to this key (generateContent):\n")
    for model in google.models.list():
        actions = getattr(model, "supported_actions", None) or []
        if not actions or "generateContent" in actions:
            print(f"  {model.name}")
    print("\nPut the one you want in .env as GOOGLE_MODEL=<name without 'models/'>")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the configured LLM backend.")
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default=None)
    parser.add_argument("--list-models", action="store_true", help="list Google models and exit")
    args = parser.parse_args()

    if args.provider:
        settings.llm_provider = args.provider
        get_provider.cache_clear()

    if args.list_models:
        return list_google_models()

    signature = client.model_signature()
    print(f"Provider: {signature}")
    print(f"Mandated by the brief: {'yes' if signature.is_mandated else 'NO -- development only'}\n")

    # 1. plain completion
    print("[1/2] plain completion ...", end=" ", flush=True)
    try:
        text = client.complete(
            "You are a terse clinical assistant.",
            "Name the single most common cause of euvolaemic hyponatraemia. Answer in under 10 words.",
            max_tokens=200,
        )
    except Exception as exc:  # noqa: BLE001 -- this script exists to surface it
        print("FAILED")
        print(f"      {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print("ok")
    print(f"      {text.strip()[:140]}")

    # 2. structured output -- the contract the agent actually relies on
    print("\n[2/2] structured output ...", end=" ", flush=True)
    try:
        payload = client.complete_json(
            "You classify clinical evidence. Return only JSON matching the schema.",
            "For SIADH, give two findings: 'high urine osmolality' and 'peripheral oedema'. "
            "Mark each as supports or contradicts, with a weight in [0,1].",
            PROBE_SCHEMA,
            max_tokens=800,
        )
    except Exception as exc:  # noqa: BLE001
        print("FAILED")
        print(f"      {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print("ok")

    causes = payload.get("causes", [])
    problems = []
    if not isinstance(causes, list) or not causes:
        problems.append("no 'causes' array returned")
    for item in causes if isinstance(causes, list) else []:
        missing = {"name", "polarity", "weight"} - set(item)
        if missing:
            problems.append(f"item missing {sorted(missing)}")
        if item.get("polarity") not in (None, "supports", "contradicts"):
            problems.append(f"polarity {item['polarity']!r} is outside the enum")

    for item in causes if isinstance(causes, list) else []:
        print(f"      {item.get('polarity','?'):<12} {item.get('weight','?'):<6} {item.get('name','?')}")

    if problems:
        print("\n  SCHEMA NOT HONOURED:", file=sys.stderr)
        for problem in problems:
            print(f"    - {problem}", file=sys.stderr)
        print(
            "\n  The agent depends on this contract. Fix the model choice or the\n"
            "  schema translation before running the pipeline.",
            file=sys.stderr,
        )
        return 1

    print(f"\nBackend usable: {signature}")
    if not signature.is_mandated:
        print("Reminder: headline metrics must come from Claude Opus 4.x.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
