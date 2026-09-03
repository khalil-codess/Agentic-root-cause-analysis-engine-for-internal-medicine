"""Tests for PHI de-identification and near-duplicate handling.

The safety property under test is not "does it redact" but "does it refuse to
pretend". A scrubber that silently downgrades to a weaker engine hands back text
that looks clean and is not — the worst possible outcome for PHI.
"""

from __future__ import annotations

import pytest

from eval.run_eval import duplicate_groups, split_cases
from rca.data.deidentify import (
    DeidentificationUnavailable,
    PHIFinding,
    deidentify_case,
    deidentify_text,
    engine_name,
    find_near_duplicates,
    jaccard,
    presidio_available,
    redact,
    scan,
    scan_regex,
    shingles,
)
from rca.schemas import LabValue, PatientCase


def dyspnea_case(case_id: str, hpi: str) -> PatientCase:
    return PatientCase(case_id=case_id, presentation="dyspnea", hpi=hpi)


# --------------------------------------------------------------------------- #
# Refusing to pretend                                                          #
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(presidio_available(), reason="Presidio installed: no fallback path to test")
def test_scanning_refuses_rather_than_silently_downgrading():
    """Without Presidio, names cannot be found. Returning a 'clean' result anyway
    would be the single most dangerous behaviour this module could have."""
    with pytest.raises(DeidentificationUnavailable, match="names cannot be detected"):
        scan("Patient Mohamed Khalil was admitted on 12/03/1958.")


def test_the_weaker_engine_must_be_asked_for_explicitly():
    redacted, findings = deidentify_text("Contact: a@b.com", allow_regex=True)
    assert "[EMAIL_ADDRESS]" in redacted
    assert findings


def test_engine_name_reports_what_will_actually_run():
    assert engine_name(allow_regex=False) in {"presidio", "none"}
    assert engine_name(allow_regex=True) in {"presidio", "regex"}


@pytest.mark.skipif(presidio_available(), reason="Presidio detects names")
def test_regex_engine_cannot_find_names_and_does_not_claim_to():
    """The documented limitation, asserted so it stays documented. If this ever
    starts passing, the regex engine gained a name detector and the module's
    safety story needs rewriting."""
    findings = scan_regex("Patient Mohamed Khalil presented with dyspnoea.")
    assert not any(f.entity == "PERSON" for f in findings)


# --------------------------------------------------------------------------- #
# Detection & redaction                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("text", "entity"),
    [
        ("write to khalil@insat.ucar.tn today", "EMAIL_ADDRESS"),
        ("seen on 12/03/1958 in clinic", "DATE_TIME"),
        ("call +216 71 234 567 now", "PHONE_NUMBER"),
        ("MRN: A82-4471 filed", "MRN"),
        ("host 192.168.1.10 logged", "IP_ADDRESS"),
    ],
)
def test_structured_identifiers_are_detected(text, entity):
    assert any(f.entity == entity for f in scan_regex(text))


def test_clinical_values_are_not_mistaken_for_identifiers():
    """Redacting "122 mmol/L" would destroy the case. Lab values must survive."""
    redacted, _ = deidentify_text("Serum sodium 122 mmol/L, urine osmolality 420.", allow_regex=True)
    assert "122" in redacted and "420" in redacted


def test_overlapping_spans_collapse_into_one_placeholder():
    """Two detectors flagging the same characters must not nest placeholders."""
    text = "AAAABBBBCCCC"
    out = redact(text, [PHIFinding("X", 0, 6, "AAAABB", 0.9), PHIFinding("Y", 4, 8, "BBBB", 0.9)])
    assert out == "[X]CCCC"


def test_redaction_is_applied_right_to_left():
    """Replacing left to right shifts every later offset; a regression here
    corrupts the tail of every multi-span text.

    This is a property of `redact()`'s mechanics, not of whichever engine found
    the spans -- so it is tested directly against hand-built findings rather
    than through `deidentify_text()`. Going through the live pipeline would make
    the test's outcome depend on which engine happens to be installed: `scan()`
    prefers Presidio whenever it is available regardless of `allow_regex`, and
    Presidio's real NER may not draw the exact same span boundaries as the
    regex fallback this test used to rely on implicitly.
    """
    text = "a@b.com and c@d.com"
    findings = [
        PHIFinding("EMAIL_ADDRESS", 0, 7, "a@b.com", 0.9),
        PHIFinding("EMAIL_ADDRESS", 12, 19, "c@d.com", 0.9),
    ]
    assert redact(text, findings) == "[EMAIL_ADDRESS] and [EMAIL_ADDRESS]"


def test_redaction_of_nothing_returns_the_text_unchanged():
    assert redact("no phi here", []) == "no phi here"


# --------------------------------------------------------------------------- #
# Case-level scrubbing                                                         #
# --------------------------------------------------------------------------- #
def test_case_scrubbing_keeps_the_clinically_load_bearing_fields():
    """Labs, demographics and the gold label are structured and non-identifying;
    redacting them would leave a case the engine cannot reason about."""
    case = PatientCase(
        case_id="t1",
        presentation="hyponatremia",
        hpi="Seen 03/04/2025, contact family@mail.com.",
        pmh=["followed since 01/02/2020"],
        labs=[LabValue(name="serum_sodium", value=122, reference_low=135, reference_high=145)],
        demographics={"age": 68, "sex": "F"},
        gold_root_cause="SIADH",
    )
    scrubbed, findings = deidentify_case(case, allow_regex=True)

    assert "[DATE_TIME]" in scrubbed.hpi
    assert "[EMAIL_ADDRESS]" in scrubbed.hpi
    assert "[DATE_TIME]" in scrubbed.pmh[0]
    assert scrubbed.labs == case.labs
    assert scrubbed.demographics == case.demographics
    assert scrubbed.gold_root_cause == "SIADH"
    assert len(findings) >= 3


def test_case_scrubbing_does_not_mutate_the_original():
    case = PatientCase(case_id="t2", presentation="dyspnea", hpi="Seen 03/04/2025.")
    deidentify_case(case, allow_regex=True)
    assert case.hpi == "Seen 03/04/2025."


# --------------------------------------------------------------------------- #
# Near-duplicates                                                              #
# --------------------------------------------------------------------------- #
def test_jaccard_bounds():
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, set()) == 0.0
    assert jaccard({"a", "b"}, {"a", "b"}) == 1.0


def test_shingles_normalise_whitespace_and_case():
    assert shingles("Ab  Cd", 2) == shingles("ab cd", 2)


def test_near_identical_cases_are_flagged_and_distinct_ones_are_not():
    same_a = dyspnea_case("a", "Progressive exertional dyspnoea with ankle oedema and orthopnoea.")
    same_b = dyspnea_case("b", "Progressive exertional dyspnoea with ankle oedema and orthopnoea!")
    different = dyspnea_case("c", "Sudden pleuritic chest pain with haemoptysis and tachycardia.")

    pairs = find_near_duplicates([same_a, same_b, different], threshold=0.7)
    assert [(p.left_id, p.right_id) for p in pairs] == [("a", "b")]
    assert pairs[0].similarity > 0.9


def test_duplicate_groups_are_transitive():
    """A~B and B~C must put A, B and C together even when A and C alone are not
    similar enough to pair — otherwise a chain of paraphrases still leaks.

    The chain premise is asserted first: with character k-grams it is easy to build
    three strings that *look* like a chain but are not one (repetitive text
    collapses to a handful of distinct shingles), and the grouping assertion below
    would then pass for the wrong reason.
    """
    base = (
        "Progressive exertional dyspnoea with bilateral ankle oedema, orthopnoea and paroxysmal "
        "nocturnal dyspnoea, worse on exertion and relieved by rest, no fever, no cough, "
        "no chest pain, no haemoptysis, no recent travel and no known thrombophilia."
    ).split()

    def variant(changed: int) -> str:
        words = list(base)
        for i in range(changed):
            words[i] = f"alt{i}"
        return " ".join(words)

    threshold = 0.83
    a, b, c = dyspnea_case("a", variant(0)), dyspnea_case("b", variant(2)), dyspnea_case("c", variant(4))
    sa, sb, sc = shingles(a.hpi), shingles(b.hpi), shingles(c.hpi)

    assert jaccard(sa, sb) >= threshold, "premise: A and B must pair"
    assert jaccard(sb, sc) >= threshold, "premise: B and C must pair"
    assert jaccard(sa, sc) < threshold, "premise: A and C must NOT pair directly"

    groups = duplicate_groups([a, b, c], threshold=threshold)
    assert len(groups) == 1
    assert {case.case_id for case in groups[0]} == {"a", "b", "c"}


def test_unrelated_cases_form_their_own_groups():
    cases = [dyspnea_case(str(i), f"unrelated clinical narrative number {i} " * 3) for i in range(5)]
    assert len(duplicate_groups(cases, threshold=0.95)) == 5


# --------------------------------------------------------------------------- #
# Duplicate-aware splitting                                                    #
# --------------------------------------------------------------------------- #
def _paired_corpus(n_pairs: int = 20) -> list[PatientCase]:
    cases = []
    for i in range(n_pairs):
        body = f"Progressive exertional dyspnoea variant {i} with ankle oedema and orthopnoea"
        cases.append(dyspnea_case(f"p{i}a", body + "."))
        cases.append(dyspnea_case(f"p{i}b", body + "!"))
    return cases


def test_group_aware_split_keeps_duplicates_on_one_side():
    """Regression, measured on the 300 DDXPlus cases: a per-case split left 69
    near-duplicate pairs straddling calibration and test, so thresholds fitted on
    one side were evaluated on the other side's copies."""
    cases = _paired_corpus()
    split = split_cases(cases, 0.5, seed=1, duplicate_threshold=0.85)

    calibration = {c.case_id for c in split.calibration}
    test = {c.case_id for c in split.test}
    straddling = [
        p
        for p in find_near_duplicates(cases, threshold=0.85)
        if {p.left_id, p.right_id} & calibration and {p.left_id, p.right_id} & test
    ]
    assert straddling == []


def test_per_case_split_is_available_but_leaks():
    """The naive behaviour is still reachable for an already-deduplicated corpus —
    and this test records why it is not the default."""
    cases = _paired_corpus()
    split = split_cases(cases, 0.5, seed=1, duplicate_threshold=None)

    calibration = {c.case_id for c in split.calibration}
    test = {c.case_id for c in split.test}
    straddling = [
        p
        for p in find_near_duplicates(cases, threshold=0.85)
        if {p.left_id, p.right_id} & calibration and {p.left_id, p.right_id} & test
    ]
    assert straddling, "the paired corpus should leak under a per-case split"


def test_split_covers_every_case_exactly_once():
    cases = _paired_corpus(10)
    split = split_cases(cases, 0.5, seed=3)
    ids = [c.case_id for c in split.calibration] + [c.case_id for c in split.test]
    assert sorted(ids) == sorted(c.case_id for c in cases)


def test_split_is_reproducible_for_a_given_seed():
    cases = _paired_corpus(10)
    first = split_cases(cases, 0.5, seed=7).manifest
    second = split_cases(cases, 0.5, seed=7).manifest
    assert first == second
