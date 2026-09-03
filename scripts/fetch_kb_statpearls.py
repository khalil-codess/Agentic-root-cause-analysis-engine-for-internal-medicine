"""Populate the KB from StatPearls (NCBI Bookshelf).

StatPearls is peer-reviewed, clinician-written reference narrative hosted by the
NIH, structured in exactly the sections root-cause reasoning needs (Etiology,
Pathophysiology, Evaluation, Differential Diagnosis). It is a much closer stand-in
for the brief's mandated MSD/Merck narrative than Wikipedia.

LICENCE -- READ BEFORE USING THE OUTPUT
--------------------------------------
StatPearls is **CC BY-NC-ND 4.0**, which is *more* restrictive than Wikipedia's
CC BY-SA:
  * BY  -- attribution required. Satisfied: every passage carries source + section
          + URL through `Passage.citation`.
  * NC  -- **non-commercial use only**. This is an industrial internship: if the
          engine is ever productised, this KB may not ship with it.
  * ND  -- **no derivative works**. Chunking and indexing for internal retrieval is
          defensible as internal use; redistributing the chunks is not.
          `data/kb_sources/` is gitignored, keep it that way.

Get the mentor's written position on the commercial question before this KB
becomes the one the evaluation runs on. If the answer is "this may become a
product", stay on Wikipedia (CC BY-SA permits commercial use) or licence MSD.

Article selection is **curated, not searched**: NCBI's book index resolves titles
poorly and auto-picking silently returned "Pediatric Asthma" for adult dyspnea and
"Right Heart Failure" for heart failure. Every id below was checked by hand, and
`--verify` re-checks each fetched page's title against the expectation.

Usage:
    python scripts/fetch_kb_statpearls.py --dry-run   # list what would be fetched
    python scripts/fetch_kb_statpearls.py
"""

from __future__ import annotations

import argparse
import html as html_mod
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from config.settings import settings  # noqa: E402

BASE_URL = "https://www.ncbi.nlm.nih.gov/books"
USER_AGENT = "RCA-Research-KB/0.1 (DeepShift AI internship; educational/research use)"
LICENCE = "CC BY-NC-ND 4.0"

# Sections worth indexing for *root-cause* reasoning. Treatment, prognosis and
# patient-education sections are dropped: they never justify a cause, and every
# passage kept is a passage the retriever must rank and the model must read.
KEEP_SECTIONS = {
    "introduction",
    "etiology",
    "pathophysiology",
    "history and physical",
    "evaluation",
    "differential diagnosis",
    "pearls and other issues",
}

# (NBK accession, expected article title) per presentation -- hand-curated.
ARTICLES: dict[str, list[tuple[str, str]]] = {
    "hyponatremia": [
        ("NBK470386", "Hyponatremia"),
        ("NBK507777", "Syndrome of Inappropriate Antidiuretic Hormone Secretion"),
        ("NBK513297", "Hypovolemia and Hypovolemic Shock"),
        ("NBK519536", "Hypothyroidism"),
        ("NBK441832", "Adrenal Insufficiency"),
    ],
    "anaemia": [
        ("NBK499994", "Anemia"),
        ("NBK560876", "Iron Deficiency and Microcytic Hypochromic Anemia"),
        ("NBK565880", "Normochromic Normocytic Anemia"),
        ("NBK539871", "Anemia of Chronic Kidney Disease"),
        ("NBK441923", "Vitamin B12 Deficiency"),
        ("NBK540989", "Pernicious Anemia"),
        ("NBK537232", "Acute Anemia"),
        ("NBK534212", "Aplastic Anemia"),
        ("NBK541103", "Myelophthisic Anemia"),
    ],
    "dyspnea": [
        ("NBK499965", "Dyspnea"),
        ("NBK430873", "Heart Failure"),
        ("NBK560551", "Acute Pulmonary Embolism"),
        ("NBK559281", "Chronic Obstructive Pulmonary Disease"),
        ("NBK430901", "Asthma"),
        ("NBK534295", "Typical Bacterial Pneumonia"),
        ("NBK532239", "Atypical Bacterial Pneumonia"),
        ("NBK448090", "Anion Gap and Non-Anion Gap Metabolic Acidosis"),
    ],
}


def _slug(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def _strip_tags(fragment: str) -> str:
    """HTML fragment -> readable plain text."""
    fragment = re.sub(r"(?is)<(script|style|table).*?</\1>", " ", fragment)
    fragment = re.sub(r"(?i)</(p|div|li|h[1-6])>", "\n", fragment)
    fragment = re.sub(r"(?i)<li[^>]*>", "- ", fragment)
    text = re.sub(r"<[^>]+>", " ", fragment)
    text = html_mod.unescape(text)
    text = text.replace("\xa0", " ")
    # Drop inline citation markers like "[7]" that carry no clinical content.
    text = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", text)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def fetch_page(nbk: str, retries: int = 3) -> str | None:
    url = f"{BASE_URL}/{nbk}/"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=45) as resp:
                return resp.read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < retries - 1:
                wait = 5 * (2**attempt)
                print(f"    ... {e.code} on {nbk}, retrying in {wait}s")
                time.sleep(wait)
                continue
            print(f"    [!] fetch failed for {nbk}: {e}")
            return None
        except Exception as e:  # noqa: BLE001
            print(f"    [!] fetch failed for {nbk}: {e}")
            return None
    return None


def page_title(page: str) -> str:
    """The article title, taken from <title> ('Hyponatremia - StatPearls - NCBI...')."""
    match = re.search(r"(?is)<title>(.*?)</title>", page)
    if not match:
        return ""
    return html_mod.unescape(match.group(1)).split(" - ")[0].strip()


def extract_sections(page: str) -> list[tuple[str, str]]:
    """Return [(section title, text)] for the sections worth indexing.

    Bookshelf marks each section as <div id="article-NNNN.sK"><h2>Title</h2>...,
    so a section runs from its own div to the next one.
    """
    marks = [
        (m.start(), _strip_tags(m.group(1)).strip())
        for m in re.finditer(r'(?is)<div[^>]+id="[^"]*\.s\d+"[^>]*>\s*<h2[^>]*>(.*?)</h2>', page)
    ]

    out: list[tuple[str, str]] = []
    for i, (pos, title) in enumerate(marks):
        if title.lower() not in KEEP_SECTIONS:
            continue
        end = marks[i + 1][0] if i + 1 < len(marks) else len(page)
        body = _strip_tags(page[pos:end])
        # Drop the repeated heading line at the top of the body.
        body = re.sub(rf"^{re.escape(title)}\s*", "", body).strip()
        if len(body) > 120:  # skip stubs
            out.append((title, body))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Populate the KB from StatPearls ({LICENCE}).")
    parser.add_argument("--delay", type=float, default=2.0, help="Seconds between requests.")
    parser.add_argument("--force", action="store_true", help="Refetch even if the file exists.")
    parser.add_argument("--dry-run", action="store_true", help="List planned articles and exit.")
    args = parser.parse_args()

    if args.dry_run:
        for presentation, articles in ARTICLES.items():
            print(f"== {presentation} ==")
            for nbk, title in articles:
                print(f"    {nbk:<12} {title}")
        total = sum(len(a) for a in ARTICLES.values())
        print(f"\n{total} articles. Licence: {LICENCE} (non-commercial, no derivatives).")
        return 0

    written = failed = 0
    for presentation, articles in ARTICLES.items():
        pres_dir = settings.kb_sources_dir / presentation
        pres_dir.mkdir(parents=True, exist_ok=True)
        print(f"== {presentation} ==")

        for nbk, expected in articles:
            path = pres_dir / f"statpearls_{_slug(expected)}.md"
            if path.exists() and not args.force:
                print(f"    skip (exists) {path.name}")
                continue

            time.sleep(args.delay)
            page = fetch_page(nbk)
            if page is None:
                failed += 1
                continue

            actual = page_title(page)
            # A wrong id would silently poison the KB with the wrong specialty
            # (e.g. paediatric asthma cited for an adult case). Refuse it.
            if expected.lower() not in actual.lower():
                print(f"    [!] {nbk}: expected {expected!r}, page says {actual!r} -- skipped")
                failed += 1
                continue

            sections = extract_sections(page)
            if not sections:
                print(f"    [!] {nbk}: no indexable section found -- skipped")
                failed += 1
                continue

            front = (
                "---\n"
                f"source: StatPearls -- {actual} ({LICENCE})\n"
                f"url: {BASE_URL}/{nbk}/\n"
                "---\n"
            )
            body = "\n\n".join(f"# {title}\n{text}" for title, text in sections)
            path.write_text(front + body + "\n", encoding="utf-8")
            written += 1
            print(f"    {len(body):6d} chars, {len(sections)} sections -> {path.name}")

    print(f"\nWrote {written} article(s); {failed} failed/skipped.")
    print(f"Licence: {LICENCE} -- non-commercial, no derivatives. Keep data/kb_sources/ out of VCS.")
    print("Next: python scripts/check_kb_sources.py && python scripts/build_kb.py --recreate")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
