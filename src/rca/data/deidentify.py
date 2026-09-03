"""PHI de-identification and near-duplicate detection.

Two safeguards the brief requires before synthetic or real vignettes enter the
corpus: strip protected health information, and detect vignettes that are near
copies of their seed case (a data factory that paraphrases its seeds inflates
every metric computed on the result).

Why the regex engine is not the default
---------------------------------------
Presidio (NER-backed) is the real engine. A regex fallback exists because the
install is heavy, but it is **opt-in, never automatic**: regex reliably catches
*structured* identifiers -- dates, phone numbers, emails, record numbers -- and
cannot catch **names**, which are the most common PHI of all. Falling back
silently would hand back text that looks scrubbed and is not, which is worse than
refusing to scrub it. So `deidentify_text` raises unless the caller either has
Presidio or explicitly accepts the weaker engine.

Near-duplicate detection
------------------------
Character k-gram shingling with Jaccard similarity. Chosen over embedding
similarity because it is deterministic, needs no model, and catches exactly the
failure mode that matters here -- a vignette reusing its seed's wording -- rather
than mere topical closeness, which is expected and fine between two cases of the
same disease.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from rca.schemas import PatientCase

# Entity types requested from Presidio, and covered by the regex fallback where noted.
PHI_ENTITIES = [
    "PERSON",  # NER only
    "LOCATION",  # NER only
    "ORGANIZATION",  # NER only
    "DATE_TIME",
    "PHONE_NUMBER",
    "EMAIL_ADDRESS",
    "US_SSN",
    "MEDICAL_LICENSE",
    "IP_ADDRESS",
    "URL",
]

# Structured identifiers a regex can find. Names are deliberately absent: there is
# no honest regex for them, which is the whole reason this engine is not default.
REGEX_PATTERNS: dict[str, re.Pattern] = {
    "EMAIL_ADDRESS": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "PHONE_NUMBER": re.compile(r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{2,4}(?:[\s.-]\d{2,4}){2,3}(?!\d)"),
    "US_SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "DATE_TIME": re.compile(
        r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b"
    ),
    "MRN": re.compile(r"\b(?:MRN|NIP|dossier)\s*:?\s*[A-Z0-9-]{4,}\b", re.I),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "URL": re.compile(r"https?://\S+"),
}


class DeidentificationUnavailable(RuntimeError):
    """Presidio is not installed and the weaker engine was not explicitly accepted."""


@dataclass(frozen=True)
class PHIFinding:
    """One span of suspected PHI."""

    entity: str
    start: int
    end: int
    text: str
    score: float


@lru_cache(maxsize=1)
def _presidio():
    """The Presidio analyzer, or None if it (or its spaCy model) is unavailable."""
    try:
        from presidio_analyzer import AnalyzerEngine

        return AnalyzerEngine()
    except Exception:  # noqa: BLE001 -- absence is a supported state, not an error
        return None


def presidio_available() -> bool:
    return _presidio() is not None


def engine_name(allow_regex: bool = False) -> str:
    """Which engine will actually run: 'presidio', 'regex', or 'none'."""
    if presidio_available():
        return "presidio"
    return "regex" if allow_regex else "none"


# --------------------------------------------------------------------------- #
# Scanning                                                                     #
# --------------------------------------------------------------------------- #
def scan_regex(text: str) -> list[PHIFinding]:
    """Structured identifiers only. Cannot find names -- see the module docstring."""
    findings: list[PHIFinding] = []
    for entity, pattern in REGEX_PATTERNS.items():
        for match in pattern.finditer(text):
            findings.append(
                PHIFinding(
                    entity=entity,
                    start=match.start(),
                    end=match.end(),
                    text=match.group(),
                    score=0.6,  # pattern match, not a model judgement
                )
            )
    return sorted(findings, key=lambda f: f.start)


def scan_presidio(text: str, language: str = "en") -> list[PHIFinding]:
    analyzer = _presidio()
    if analyzer is None:
        raise DeidentificationUnavailable("presidio-analyzer is not installed")
    results = analyzer.analyze(text=text, entities=PHI_ENTITIES, language=language)
    return sorted(
        (
            PHIFinding(
                entity=r.entity_type,
                start=r.start,
                end=r.end,
                text=text[r.start : r.end],
                score=r.score,
            )
            for r in results
        ),
        key=lambda f: f.start,
    )


def scan(text: str, *, allow_regex: bool = False, language: str = "en") -> list[PHIFinding]:
    """Find PHI spans. Raises unless a usable engine is available.

    `allow_regex=True` is an explicit statement that structured identifiers are
    enough for this text -- true for machine-generated vignettes with no free-text
    names, false for anything derived from a real record.
    """
    if presidio_available():
        return scan_presidio(text, language=language)
    if allow_regex:
        return scan_regex(text)
    raise DeidentificationUnavailable(
        "presidio-analyzer is not installed, so names cannot be detected. "
        "Install it (`pip install presidio-analyzer && python -m spacy download en_core_web_lg`) "
        "or pass allow_regex=True to accept structured-identifier matching only."
    )


# --------------------------------------------------------------------------- #
# Redaction                                                                    #
# --------------------------------------------------------------------------- #
def redact(text: str, findings: list[PHIFinding]) -> str:
    """Replace each span with `[ENTITY]`, right to left so offsets stay valid.

    Overlapping spans are collapsed: two engines flagging the same characters must
    not produce nested placeholders.
    """
    if not findings:
        return text

    merged: list[PHIFinding] = []
    for finding in sorted(findings, key=lambda f: (f.start, -f.end)):
        if merged and finding.start < merged[-1].end:
            if finding.end > merged[-1].end:  # extend the existing span
                merged[-1] = PHIFinding(
                    merged[-1].entity, merged[-1].start, finding.end,
                    text[merged[-1].start : finding.end], max(merged[-1].score, finding.score),
                )
            continue
        merged.append(finding)

    out = text
    for finding in reversed(merged):
        out = out[: finding.start] + f"[{finding.entity}]" + out[finding.end :]
    return out


def deidentify_text(text: str, *, allow_regex: bool = False, language: str = "en") -> tuple[str, list[PHIFinding]]:
    """Return (redacted text, what was removed)."""
    findings = scan(text, allow_regex=allow_regex, language=language)
    return redact(text, findings), findings


def deidentify_case(
    case: PatientCase, *, allow_regex: bool = False, language: str = "en"
) -> tuple[PatientCase, list[PHIFinding]]:
    """Scrub the free-text fields of a case.

    Labs, demographics and the gold label are left alone: they are structured,
    already non-identifying, and redacting them would destroy the case. `hpi`,
    `pmh`, `medications` and `comorbidities` are where prose -- and therefore PHI --
    lives.
    """
    findings: list[PHIFinding] = []

    hpi, hpi_findings = deidentify_text(case.hpi, allow_regex=allow_regex, language=language)
    findings += hpi_findings

    def scrub_list(values: list[str]) -> list[str]:
        out = []
        for value in values:
            cleaned, found = deidentify_text(value, allow_regex=allow_regex, language=language)
            findings.extend(found)
            out.append(cleaned)
        return out

    scrubbed = case.model_copy(
        update={
            "hpi": hpi,
            "pmh": scrub_list(case.pmh),
            "medications": scrub_list(case.medications),
            "comorbidities": scrub_list(case.comorbidities),
        }
    )
    return scrubbed, findings


# --------------------------------------------------------------------------- #
# Near-duplicate detection                                                     #
# --------------------------------------------------------------------------- #
def shingles(text: str, k: int = 5) -> set[str]:
    """Character k-grams of the normalised text."""
    normalised = re.sub(r"\s+", " ", text.lower().strip())
    if len(normalised) < k:
        return {normalised} if normalised else set()
    return {normalised[i : i + k] for i in range(len(normalised) - k + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def case_text(case: PatientCase) -> str:
    """The prose of a case, for duplicate comparison."""
    parts = [case.hpi, " ".join(case.pmh), " ".join(case.medications), " ".join(case.comorbidities)]
    return " ".join(p for p in parts if p)


@dataclass(frozen=True)
class DuplicatePair:
    left_id: str
    right_id: str
    similarity: float


def find_near_duplicates(
    cases: list[PatientCase], *, threshold: float = 0.8, k: int = 5
) -> list[DuplicatePair]:
    """Pairs of cases whose prose overlaps above `threshold`, most similar first.

    Quadratic, deliberately: on the tens-to-hundreds of curated or generated cases
    this guards, an exact answer is worth more than the complexity of MinHash.
    """
    fingerprints = [(case.case_id, shingles(case_text(case), k)) for case in cases]
    pairs: list[DuplicatePair] = []
    for i, (left_id, left) in enumerate(fingerprints):
        for right_id, right in fingerprints[i + 1 :]:
            score = jaccard(left, right)
            if score >= threshold:
                pairs.append(DuplicatePair(left_id, right_id, score))
    return sorted(pairs, key=lambda p: -p.similarity)
