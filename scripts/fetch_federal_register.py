"""Build the eval set from real Federal Register abstracts.

Task: which financial regulator published this? The label comes from the
document's own metadata, so nobody hand-labelled (or invented) anything.

Agency names and their initials are blanked out of the text. Left in, the task
is string matching and every model scores near 100%.

Federal Register text is a U.S. government work in the public domain.
"""

import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evalgate.pii import redact  # noqa: E402

API = "https://www.federalregister.gov/api/v1/documents.json"
AGENCIES = {
    "sec": "securities-and-exchange-commission",
    "cftc": "commodity-futures-trading-commission",
    "fdic": "federal-deposit-insurance-corporation",
    "fed": "federal-reserve-system",
    "occ": "comptroller-of-the-currency",
    "fincen": "financial-crimes-enforcement-network",
}
GIVEAWAYS = re.compile(
    r"Securities and Exchange Commission|Commodity Futures Trading Commission|"
    r"Federal Deposit Insurance Corporation|Board of Governors of the Federal Reserve System|"
    r"Federal Reserve( System| Board| Banks?)?|Office of the Comptroller of the Currency|"
    r"Comptroller of the Currency|Financial Crimes Enforcement Network|"
    r"\b(SEC|CFTC|FDIC|OCC|FinCEN|FRB|Board|Commission|Corporation)\b"
)
PER_LABEL = 200


def pull(label: str, slug: str) -> list[dict]:
    query = [
        ("conditions[agencies][]", slug),
        ("conditions[type][]", "RULE"),
        ("conditions[type][]", "PRORULE"),
        ("conditions[publication_date][lte]", "2026-09-30"),
        ("order", "newest"),
        ("per_page", "600"),
    ] + [("fields[]", f) for f in ("document_number", "abstract", "agencies")]
    with urllib.request.urlopen(f"{API}?{urllib.parse.urlencode(query)}", timeout=90) as resp:
        docs = json.load(resp)["results"]
    ours = set(AGENCIES.values())
    rows, seen = [], set()
    for d in docs:
        abstract = " ".join((d.get("abstract") or "").split())
        published_by = {a.get("slug") for a in d["agencies"]} & ours
        if len(abstract) < 150 or published_by != {slug}:  # joint rules have no single right answer
            continue
        text = redact(GIVEAWAYS.sub("[agency]", abstract)).text
        if text.lower() in seen:  # re-issued verbatim; would straddle train and test
            continue
        seen.add(text.lower())
        rows.append({"id": d["document_number"], "text": text, "label": label})
    return rows[:PER_LABEL]


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "data" / "rulemakings.jsonl"
    rows = sorted((r for k, v in AGENCIES.items() for r in pull(k, v)), key=lambda r: r["id"])
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} cases to {out}")
    for label in AGENCIES:
        print(f"  {label}: {sum(r['label'] == label for r in rows)}")


if __name__ == "__main__":
    main()
