"""Published case reports as clinician-established ground truth.

The gap this fills
------------------
The brief reserves headline metrics for clinician-curated cases. The project's
clinician validated the 17 UMLS mappings but was not available for case curation,
and the alternatives each fall short: DDXPlus carries no laboratory values and
covers only dyspnoea; synthetic vignettes are generated *from* the ontology and so
cannot validate reasoning *with* it.

Published case reports close that gap on the one axis that matters most: the
diagnosis is the one reached by the clinicians who actually treated the patient,
and it has been through peer review. It is not *this* project's clinician, but it
is clinician-established truth -- and unlike every other corpus available here, the
cases carry **real laboratory values across all three presentations**.

PUBLICATION BIAS -- must be reported alongside any metric
=========================================================
A case report is published *because it is unusual*. This corpus therefore
over-represents atypical presentations and under-represents the routine ones a
clinician actually meets. That makes it a demanding test set and a poor
prevalence-weighted one; conclusions about accuracy must be stated with that
caveat rather than quietly generalised.

Two independent signals for the label
-------------------------------------
The gold cause comes from the **search query** -- an article retrieved by a SIADH
query is a SIADH case -- and is then confirmed by a **blind critique** that reads the
extracted case without being told the label. Extraction is instructed never to
name the diagnosis, so the critique is a genuine reading rather than a lookup.
Cases where the two signals disagree are discarded.

Licensing
---------
Only the PMC Open Access subset is used, and the licence URL of each article is
recorded in `provenance`. Full texts stay under `data/case_reports/` and out of
version control, like every other corpus in this project.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from rca.schemas import LabValue, PatientCase

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
OPEN_ACCESS = '"open access"[filter]'
CASE_REPORT = '"case reports"[Publication Type]'

# PMC query per ontology cause. Deliberately specific: a loose query returns
# articles that merely mention the term, and a mislabelled case in an evaluation
# set is worse than a missing one.
CAUSE_QUERIES: dict[tuple[str, str], str] = {
    ("hyponatremia", "SIADH"): "SIADH[Title] OR (inappropriate antidiuretic[Title])",
    ("hyponatremia", "Hypovolaemic hyponatraemia"): "hypovolemic hyponatremia[Title]",
    ("hyponatremia", "Hypervolaemic hyponatraemia"): "hypervolemic hyponatremia[Title]",
    ("hyponatremia", "Pseudohyponatraemia / translocational"): "pseudohyponatremia[Title]",
    ("hyponatremia", "Endocrine (hypothyroidism / adrenal insufficiency)"):
        "(adrenal insufficiency[Title] OR hypothyroidism[Title]) AND hyponatremia[Title]",
    ("anaemia", "Iron-deficiency anaemia"): "iron deficiency anemia[Title]",
    ("anaemia", "Anaemia of chronic disease / inflammation"): "anemia of chronic disease[Title]",
    ("anaemia", "B12 / folate deficiency"):
        "(vitamin B12 deficiency[Title] OR pernicious anemia[Title] OR folate deficiency[Title])",
    ("anaemia", "Haemolytic anaemia"): "hemolytic anemia[Title]",
    ("anaemia", "Acute blood loss"): "acute blood loss anemia[Title]",
    ("anaemia", "Bone marrow failure / infiltration"):
        "(aplastic anemia[Title] OR myelophthisic[Title])",
    # Requiring "dyspnea" in the title as well returned 4 articles: a heart-failure
    # case report has no reason to name the symptom there. The query defines the
    # *cause*; the presentation is assigned by us and checked by the critique.
    ("dyspnea", "Heart failure"): "(heart failure[Title] OR cardiac failure[Title])",
    ("dyspnea", "Pulmonary embolism"): "pulmonary embolism[Title]",
    ("dyspnea", "COPD / asthma exacerbation"):
        "(COPD exacerbation[Title] OR asthma exacerbation[Title])",
    ("dyspnea", "Pneumonia / infection"): "pneumonia[Title]",
    ("dyspnea", "Metabolic (acidosis, etc.)"):
        "(metabolic acidosis[Title] OR diabetic ketoacidosis[Title])",
}

EXTRACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "usable": {"type": "boolean"},
        "age": {"type": "integer"},
        "sex": {"type": "string", "enum": ["male", "female", "unknown"]},
        "hpi": {"type": "string"},
        "pmh": {"type": "array", "items": {"type": "string"}},
        "medications": {"type": "array", "items": {"type": "string"}},
        "labs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "value": {"type": "number"},
                    "unit": {"type": "string"},
                    "reference_low": {"type": "number"},
                    "reference_high": {"type": "number"},
                },
                "required": ["name", "value", "unit", "reference_low", "reference_high"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["usable", "age", "sex", "hpi", "pmh", "medications", "labs"],
    "additionalProperties": False,
}

SYSTEM_EXTRACT = """You convert a published clinical case report into a structured patient record
for a diagnostic reasoning benchmark.

Rules:
- Report the patient **as they presented**, before the diagnosis was established.
- **NEVER name the final diagnosis**, and never use wording that gives it away. The
  record must let a reader reason to the diagnosis, not read it off.
- Extract laboratory values as numbers with units and a reference range. Use the
  ranges the article gives; where it gives none, use the conventional adult range.
- Include investigations that came back normal -- a record where every test is
  abnormal is not a real patient.
- Exclude treatment, response to treatment and follow-up: they reveal the answer.
- Set usable=false if the article is a review, has no individual patient, or gives
  too little clinical detail to reason from. Do not invent data to fill it out.
"""


@dataclass
class Article:
    """One PMC Open Access article."""

    pmcid: str
    title: str
    body: str
    licence: str

    @property
    def url(self) -> str:
        return f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{self.pmcid}/"


def _get(url: str, timeout: int = 60) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read().decode("utf-8", "ignore")


def search(presentation: str, cause: str, retmax: int = 10) -> list[str]:
    """PMCIDs of open-access case reports for one cause."""
    query = CAUSE_QUERIES.get((presentation, cause))
    if not query:
        return []
    term = f"({query}) AND {CASE_REPORT} AND {OPEN_ACCESS}"
    url = f"{EUTILS}/esearch.fcgi?db=pmc&term={urllib.parse.quote(term)}&retmax={retmax}&retmode=json"
    return json.loads(_get(url))["esearchresult"].get("idlist", [])


def _strip(fragment: str) -> str:
    text = re.sub(r"(?is)<(table-wrap|fig|ref-list|back)[^>]*>.*?</\1>", " ", fragment)
    text = re.sub(r"<[^>]+>", " ", text)
    return " ".join(text.split())


def fetch(pmcid: str) -> Article | None:
    """Full text of one article, or None when the body is not open."""
    xml = _get(f"{EUTILS}/efetch.fcgi?db=pmc&id={pmcid}&rettype=xml")

    def section(tag: str) -> str:
        match = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", xml, re.S)
        return _strip(match.group(1)) if match else ""

    body = section("body")
    if len(body) < 800:  # abstract-only record: nothing to reason from
        return None

    licence = ""
    match = re.search(r'<license[^>]*xlink:href="([^"]+)"', xml)
    if match:
        licence = match.group(1)

    return Article(pmcid=pmcid, title=section("article-title"), body=body, licence=licence)


def extract(article: Article, presentation: str, cause: str, index: int = 0) -> PatientCase | None:
    """Turn an article into a PatientCase, or None if it is not usable.

    The article names its own diagnosis throughout; the extraction prompt is what
    keeps it out of the record. Without that, the critique below would simply be
    reading the label back.
    """
    from rca.llm import client

    payload = client.complete_json(
        SYSTEM_EXTRACT,
        f"Presentation under study: {presentation}\n\nCase report:\n{article.body[:12000]}",
        EXTRACT_SCHEMA,
    )
    if not payload.get("usable"):
        return None

    labs = [
        LabValue(
            name=str(lab["name"]).strip().lower().replace(" ", "_"),
            value=float(lab["value"]),
            unit=lab.get("unit"),
            reference_low=lab.get("reference_low"),
            reference_high=lab.get("reference_high"),
        )
        for lab in payload.get("labs", [])
    ]

    slug = re.sub(r"[^a-z0-9]+", "_", cause.lower())[:24].strip("_")
    return PatientCase(
        case_id=f"pmc{article.pmcid}_{slug}_{index}",
        presentation=presentation,
        demographics={"age": int(payload["age"]), "sex": payload["sex"]},
        hpi=payload["hpi"],
        pmh=list(payload.get("pmh") or []),
        medications=list(payload.get("medications") or []),
        labs=labs,
        gold_root_cause=cause,
        provenance=f"case_report:PMC{article.pmcid}:{article.licence or 'licence-unknown'}",
    )


def leaks_diagnosis(case: PatientCase, cause: str) -> list[str]:
    """Distinctive words from the cause that survived into the record.

    Extraction is instructed not to name the diagnosis, but instructions are not
    guarantees. A record that states its own answer makes both the critique and the
    evaluation meaningless, so it is checked rather than trusted.
    """
    stop = {"of", "and", "the", "or", "acute", "chronic", "disease", "cause", "etc"}
    words = [w for w in re.findall(r"[a-z]{5,}", cause.lower()) if w not in stop]
    haystack = " ".join([case.hpi, " ".join(case.pmh), " ".join(case.medications)]).lower()
    return [w for w in words if w in haystack]


def collect(
    presentation: str,
    cause: str,
    *,
    wanted: int = 3,
    pool: int = 10,
    delay: float = 0.4,
) -> tuple[list[PatientCase], list[tuple[str, str]]]:
    """Gather up to `wanted` vetted cases for one cause.

    Returns (accepted cases, [(pmcid, rejection reason)]). Every rejection is
    reported: a corpus builder that silently drops what it cannot handle hides
    exactly the bias a reader needs to judge.
    """
    from rca.data.synthetic import VignetteSpec, critique

    accepted: list[PatientCase] = []
    rejected: list[tuple[str, str]] = []

    for index, pmcid in enumerate(search(presentation, cause, retmax=pool)):
        if len(accepted) >= wanted:
            break
        time.sleep(delay)

        try:
            article = fetch(pmcid)
        except Exception as exc:  # noqa: BLE001 -- reported, collection continues
            rejected.append((pmcid, f"fetch failed: {type(exc).__name__}"))
            continue
        if article is None:
            rejected.append((pmcid, "no open full text"))
            continue

        try:
            case = extract(article, presentation, cause, index)
        except Exception as exc:  # noqa: BLE001
            rejected.append((pmcid, f"extraction failed: {type(exc).__name__}"))
            continue
        if case is None:
            rejected.append((pmcid, "not an individual patient case"))
            continue

        leaked = leaks_diagnosis(case, cause)
        if leaked:
            rejected.append((pmcid, f"record names its own diagnosis: {leaked}"))
            continue

        try:
            verdict = critique(case)
        except Exception as exc:  # noqa: BLE001
            rejected.append((pmcid, f"critique failed: {type(exc).__name__}"))
            continue

        spec = VignetteSpec(presentation, cause)
        if not verdict.accepts(spec):
            rejected.append((pmcid, verdict.reason(spec)))
            continue

        accepted.append(case)

    return accepted, rejected
