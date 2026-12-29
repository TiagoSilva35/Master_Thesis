"""Put each reference of the thesis next to its record in the Scopus BibTeX export.

Nothing in the thesis is changed: the result is a CSV to review
(config.toml, data.reference_matches). A reference is matched by its DOI first,
then by its title.
"""

import csv
import re
from collections import Counter
from pathlib import Path

from utils import extract_key_from_text, load_config, read_bib_entries, simplify_title


# Scopus's ID of a record, from the link in its BibTeX entry
# e.g. ".../publications/105011100657?origin=resultslist" -> "2-s2.0-105011100657"
def scopus_eid(record: dict[str, str]) -> str:
    number = re.search(r"publications/(\d+)", record.get("url", ""))
    return f"2-s2.0-{number.group(1)}" if number else ""


def first_author(entry: dict[str, str]) -> str:
    return entry.get("author", "").split(" and ")[0].strip()


def venue(entry: dict[str, str]) -> str:
    for field in ("journal", "booktitle", "publisher", "howpublished"):
        if entry.get(field):
            return entry[field]
    return ""


def main() -> None:
    config = load_config()
    references = read_bib_entries(config["thesis"]["references_path"])
    records = read_bib_entries(config["data"]["scopus_bib"])

    # Which chapters cite each reference
    chapters: dict[str, list[str]] = {}
    for chapter in sorted(Path(config["thesis"]["text"]).parent.glob("*.tex")):
        for key in extract_key_from_text(chapter)[0]:
            chapters.setdefault(key, []).append(chapter.stem)

    by_doi: dict[str, list[dict]] = {}
    by_title: dict[str, list[dict]] = {}
    for record in records:
        if record.get("doi"):
            by_doi.setdefault(record["doi"].lower(), []).append(record)
        by_title.setdefault(simplify_title(record["title"]), []).append(record)
    times_key_used = Counter(record["key"] for record in records)

    rows = []
    for reference in references:
        doi = reference.get("doi", "").lower()
        if doi in by_doi:
            method, candidates = "doi", by_doi[doi]
        elif simplify_title(reference["title"]) in by_title:
            method, candidates = "title", by_title[simplify_title(reference["title"])]
        else:
            method, candidates = "not in export", []

        row = {
            "old_key": reference["key"],
            "cited_in": "; ".join(chapters.get(reference["key"], [])) or "not cited",
            "match": method,
            "records": len(candidates),
            "scopus_key": "",
            "key_used_by_other_records": "",
            "eid": "",
            "doi": "",
            "old_title": reference["title"],
            "new_title": "",
            "old_first_author": first_author(reference),
            "new_first_author": "",
            "old_year": reference.get("year", ""),
            "new_year": "",
            "old_venue": venue(reference),
            "new_venue": "",
        }
        if len(candidates) > 1:
            # several records of the same paper: listed together, one is picked at review
            row["scopus_key"] = "; ".join(record["key"] for record in candidates)
            row["eid"] = "; ".join(scopus_eid(record) for record in candidates)
        elif candidates:
            record = candidates[0]
            row.update(
                scopus_key=record["key"],
                key_used_by_other_records=times_key_used[record["key"]] - 1,
                eid=scopus_eid(record),
                doi=record.get("doi", ""),
                new_title=record["title"],
                new_first_author=first_author(record),
                new_year=record.get("year", ""),
                new_venue=venue(record),
            )
        rows.append(row)

    with open(config["data"]["reference_matches"], "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"References in the thesis: {len(references)}")
    for method, count in Counter(row["match"] for row in rows).items():
        print(f"  matched by {method}: {count}")
    print(f"Written to {config['data']['reference_matches']}")


if __name__ == "__main__":
    main()
