"""Preview the UMLS mapping for every ontology cause -- read-only by default.

Choosing which CUI stands for a cause is a clinical judgement, so the mapping is
printed with the concept name UTS returned and reviewed *before* anything is
written into the ontology.

    python scripts/resolve_umls.py                 # preview, writes nothing
    python scripts/resolve_umls.py --write         # persist CUIs into the ontology
    python scripts/resolve_umls.py --sabs SNOMEDCT_US,RXNORM

Requires UMLS_API_KEY in .env (the API Key from your UTS profile, not a password).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from rca.ontology.build import load_ontology  # noqa: E402
from rca.ontology.graph import causes_for  # noqa: E402
from rca.ontology.umls import (  # noqa: E402
    UMLSAuthError,
    UMLSError,
    available,
    query_terms,
    resolve_label,
)

PRESENTATIONS = ("hyponatremia", "anaemia", "dyspnea")


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview/persist UMLS CUIs for ontology causes.")
    parser.add_argument("--write", action="store_true", help="persist the CUIs into the ontology")
    parser.add_argument("--sabs", default=None, help="restrict source vocabularies, e.g. SNOMEDCT_US")
    parser.add_argument("--delay", type=float, default=0.3, help="seconds between UTS calls")
    args = parser.parse_args()

    if not available():
        print("UMLS_API_KEY is not set.", file=sys.stderr)
        print("Copy the API Key from https://uts.nlm.nih.gov/uts/profile into .env", file=sys.stderr)
        return 1

    return _run(load_ontology(), args)


def _run(graph, args) -> int:
    unresolved: list[str] = []
    mapping: dict[str, list] = {}
    total = 0

    for presentation in PRESENTATIONS:
        print(f"\n== {presentation} ==")
        for label in causes_for(graph, presentation):
            time.sleep(args.delay)
            try:
                concepts = resolve_label(label, sabs=args.sabs)
            except UMLSAuthError as exc:
                # Never continue past an auth failure: every remaining cause would
                # "resolve" to nothing and the run would look merely disappointing
                # instead of broken.
                print(f"\n[!] {exc}", file=sys.stderr)
                return 2
            except UMLSError as exc:
                print(f"  {label:<52} [!] {exc}", file=sys.stderr)
                unresolved.append(label)
                continue

            total += 1
            if not concepts:
                print(f"  {label:<52} -- no match (queried: {', '.join(query_terms(label))})")
                unresolved.append(label)
                continue

            mapping[label] = concepts
            head, *rest = concepts
            print(f"  {label:<52} {head.cui:<10} {head.name}")
            for extra in rest:
                print(f"  {'':<52} {extra.cui:<10} {extra.name}  (concept additionnel)")

    print(f"\nResolved {len(mapping)}/{total} causes.")
    if unresolved:
        print("Unresolved:")
        for label in unresolved:
            print(f"  - {label}")
        print("Adjust QUERY_TERMS in src/rca/ontology/umls.py, then rerun.")

    if not args.write:
        print("\nPreview only -- nothing written. Have the clinician check the concept")
        print("names above, then rerun with --write.")
        return 0

    import pickle

    from config.settings import settings

    for node, data in graph.nodes(data=True):
        if data.get("kind") != "cause":
            continue
        concepts = mapping.get(data["label"])
        if concepts:
            data["cui"] = concepts[0].cui
            data["cuis"] = [c.cui for c in concepts]
            data["cui_names"] = [c.name for c in concepts]

    with open(settings.ontology_path, "wb") as f:
        pickle.dump(graph, f)
    print(f"\nWrote CUIs into {settings.ontology_path}")

    written = write_config(mapping)
    print(f"Wrote {written} CUI(s) into {settings.presentations_config}")
    print("The pickle is a build artefact; presentations.yaml is the source of truth,")
    print("so a later `build_ontology.py` keeps the clinician-approved mapping.")
    return 0


def write_config(mapping: dict[str, list]) -> int:
    """Persist the approved CUIs back into presentations.yaml.

    The pickled ontology is regenerated from this file by `build_ontology.py`, so
    CUIs left only in the pickle would be silently wiped by the next build. They
    belong in the curated config, where the concept names also stay reviewable in
    a diff -- a clinician-approved mapping should not be buried in a binary.

    Edited as text rather than round-tripped through PyYAML, which would discard
    the file's comments and deliberate flow style.
    """
    import re

    from config.settings import settings

    path = settings.presentations_config
    raw = path.read_text(encoding="utf-8", newline="")
    # Preserve the file's existing line endings: rewriting CRLF as LF marks every
    # line as changed and buries the two-line mapping edit in a whole-file diff.
    newline = "\r\n" if "\r\n" in raw else "\n"
    lines = raw.splitlines()
    out: list[str] = []
    pending: list | None = None
    count = 0

    for line in lines:
        name_match = re.match(r'^(\s*)- name:\s*"(.+)"\s*$', line)
        if name_match:
            pending = mapping.get(name_match.group(2))
            out.append(line)
            continue

        cui_match = re.match(r"^(\s*)cui:.*$", line)
        if cui_match and pending:
            indent = cui_match.group(1)
            head, *rest = pending
            out.append(f'{indent}cui: "{head.cui}"  # UMLS: {head.name}')
            if rest:
                extra_cuis = ", ".join(f'"{c.cui}"' for c in rest)
                extra_names = "; ".join(c.name for c in rest)
                out.append(f"{indent}cuis_extra: [{extra_cuis}]  # UMLS: {extra_names}")
            count += 1
            pending = None
            continue

        out.append(line)

    path.write_text(newline.join(out) + newline, encoding="utf-8", newline="")
    return count


if __name__ == "__main__":
    raise SystemExit(main())
