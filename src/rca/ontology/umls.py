"""UMLS / SNOMED CT / RxNorm concept resolution via the UTS REST API.

Normalising causes and findings onto UMLS CUIs is a mandated part of the stack:
it is what lets the ontology speak the same language as the rest of clinical
informatics rather than a private vocabulary of display strings.

Failure modes are kept distinct
-------------------------------
An earlier version wrapped everything in `except Exception: return None`. With a
real key that is the worst possible behaviour: a mistyped key, an expired licence
or a rate limit would resolve *nothing*, the build would report success, and every
cause would silently keep `cui=None`. So:

  * no key configured          -> `UMLSNotConfigured` (the caller decides to skip)
  * bad key / expired licence  -> `UMLSAuthError`, loudly, immediately
  * transient network trouble  -> `UMLSError` after retries
  * term genuinely not found   -> `None`  (the only silent outcome, and a real answer)

Search terms are curated, not the display labels
------------------------------------------------
The ontology's labels are written for clinicians, not for a terminology server:
13 of 17 are compound ("COPD / asthma exacerbation" is two concepts), parenthetical,
or British-spelled — and UMLS indexes `anemia`, not `anaemia`. `QUERY_TERMS` maps
each cause onto the term(s) that actually retrieve it. Compound causes map to
several terms because they genuinely denote several concepts.

CLINICAL REVIEW REQUIRED: choosing which CUI represents a cause is a clinical
judgement. Run `scripts/resolve_umls.py` to print every proposed mapping with the
concept name UMLS returned, and have the clinician check them before the CUIs are
written into the ontology.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache

from config.settings import settings

UTS_SEARCH_URL = "https://uts-ws.nlm.nih.gov/rest/search/current"


class UMLSError(RuntimeError):
    """UTS could not be reached or answered with an error."""


class UMLSAuthError(UMLSError):
    """The API key was rejected — nothing will resolve until it is fixed."""


class UMLSNotConfigured(UMLSError):
    """No UMLS_API_KEY is set."""


@dataclass(frozen=True)
class Concept:
    """One UMLS concept, kept with its name so a mapping can be eyeballed."""

    cui: str
    name: str
    source: str = ""


# Cause label -> the term(s) that actually retrieve it from UMLS.
# Compound labels map to several terms on purpose: they denote several concepts.
QUERY_TERMS: dict[str, list[str]] = {
    # hyponatraemia
    "Pseudohyponatraemia / translocational": ["pseudohyponatremia"],
    "Hypovolaemic hyponatraemia": ["hypovolemic hyponatremia"],
    "SIADH": ["syndrome of inappropriate antidiuretic hormone secretion"],
    "Hypervolaemic hyponatraemia": ["hypervolemic hyponatremia"],
    "Endocrine (hypothyroidism / adrenal insufficiency)": [
        "hypothyroidism",
        "adrenal insufficiency",
    ],
    # anaemia
    "Iron-deficiency anaemia": ["iron deficiency anemia"],
    "Anaemia of chronic disease / inflammation": ["anemia of chronic disease"],
    "B12 / folate deficiency": ["vitamin B12 deficiency", "folic acid deficiency"],
    "Haemolytic anaemia": ["hemolytic anemia"],
    "Acute blood loss": ["acute posthemorrhagic anemia"],
    # "bone marrow failure" retrieves Pancytopenia — a blood *finding*, not a cause —
    # and "bone marrow failure syndrome" retrieves hereditary OMIM syndromes. The two
    # mechanisms this label covers are named directly instead: marrow failure
    # (aplastic) and marrow infiltration (myelophthisis, the concept behind the
    # StatPearls "Myelophthisic Anemia" article already in the KB).
    "Bone marrow failure / infiltration": ["aplastic anemia", "myelophthisis"],
    # dyspnoea
    "Heart failure": ["heart failure"],
    "Pulmonary embolism": ["pulmonary embolism"],
    "COPD / asthma exacerbation": [
        "chronic obstructive pulmonary disease",
        "asthma",
    ],
    "Pneumonia / infection": ["pneumonia"],
    "Anaemia (haematological cause)": ["anemia"],
    "Metabolic (acidosis, etc.)": ["metabolic acidosis"],
}


def available() -> bool:
    """Whether a UMLS key is configured at all."""
    return bool(settings.umls_api_key)


def query_terms(label: str) -> list[str]:
    """Search term(s) for a cause label, falling back to the label itself."""
    return QUERY_TERMS.get(label, [label])


def search(term: str, *, sabs: str | None = None, page_size: int = 5, retries: int = 3) -> list[Concept]:
    """Search UTS for `term`. Raises rather than degrading to an empty list.

    `sabs` restricts the source vocabularies (e.g. "SNOMEDCT_US,RXNORM"). It is
    left unset by default: restricting the search drops concepts that exist in
    UMLS but not in those vocabularies, and the CUI — which is what the ontology
    stores — is a UMLS identifier regardless of source.
    """
    if not available():
        raise UMLSNotConfigured("UMLS_API_KEY is not set")

    import requests

    params: dict[str, str | int] = {
        "string": term,
        "apiKey": settings.umls_api_key,
        "pageSize": page_size,
    }
    if sabs:
        params["sabs"] = sabs

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(UTS_SEARCH_URL, params=params, timeout=20)
        except Exception as exc:  # noqa: BLE001 — retried, then surfaced
            last_error = exc
            time.sleep(2**attempt)
            continue

        if response.status_code in (401, 403):
            raise UMLSAuthError(
                f"UTS rejected the API key (HTTP {response.status_code}). "
                "Check UMLS_API_KEY in .env — it is the API Key from your UTS "
                "profile, not your password, and the licence must be active."
            )
        if response.status_code == 429:
            time.sleep(2 ** (attempt + 1))
            last_error = UMLSError("rate limited")
            continue
        if response.status_code >= 400:
            raise UMLSError(f"UTS returned HTTP {response.status_code} for {term!r}")

        results = response.json().get("result", {}).get("results", [])
        return [
            Concept(cui=r["ui"], name=r.get("name", ""), source=r.get("rootSource", ""))
            for r in results
            if r.get("ui") not in (None, "NONE")
        ]

    raise UMLSError(f"UTS unreachable for {term!r} after {retries} attempts: {last_error}")


@lru_cache(maxsize=2048)
def resolve_concept(term: str, sabs: str | None = None) -> str | None:
    """Best-matching CUI for `term`, or None when UMLS genuinely has no match.

    Kept for the existing call site in ontology/build.py. Prefer `resolve_label`
    when the concept *name* matters, which it does whenever a human has to check
    the mapping.
    """
    concepts = search(term, sabs=sabs, page_size=1)
    return concepts[0].cui if concepts else None


def resolve_label(label: str, *, sabs: str | None = None) -> list[Concept]:
    """Resolve a cause label to its concept(s), best match per query term.

    Returns one Concept per query term that matched; a compound cause therefore
    yields several. Order follows `QUERY_TERMS`, so the primary concept is first.
    """
    resolved: list[Concept] = []
    seen: set[str] = set()
    for term in query_terms(label):
        for concept in search(term, sabs=sabs, page_size=1):
            if concept.cui not in seen:
                seen.add(concept.cui)
                resolved.append(concept)
    return resolved
