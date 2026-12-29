import csv
import re
import tomllib
from pathlib import Path

from citation import Citation

CONFIG_PATH = Path(__file__).parent / "config.toml"


# Read config.toml; paths in it are turned into full paths, relative to the file
def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, "rb") as file:
        config = tomllib.load(file)
    for name in ("references_path", "text"):
        config["thesis"][name] = (path.parent / config["thesis"][name]).resolve()
    for name in ("scopus_export", "scopus_bib", "reference_matches"):
        config["data"][name] = (path.parent / config["data"][name]).resolve()
    return config


# Read the CSV exported from the Scopus website: one Citation per row
def read_scopus_csv(path_to_csv: Path) -> list[Citation]:
    # utf-8-sig: Scopus starts the file with an invisible marker that would otherwise
    # end up in the first column's name
    with open(path_to_csv, encoding="utf-8-sig", newline="") as file:
        return [Citation.from_scopus_csv(row) for row in csv.DictReader(file)]


# Split the records into the ones kept and the duplicates removed.
# Two records are duplicates when they have the same DOI, or the same title and the
# same first author (Scopus often indexes one paper twice: proceedings and book series).
# Of each group, the earliest record is kept; between records of the same year, one with a DOI.
def remove_duplicates(records: list[Citation]) -> tuple[list[Citation], list[Citation]]:
    def preference(record: Citation) -> tuple:
        return (record.year or 9999, record.doi is None)  # sorted() keeps export order on ties

    kept, duplicates = [], []
    seen_dois, seen_papers = set(), set()
    for record in sorted(records, key=preference):
        doi = record.doi.lower() if record.doi else None
        # without an author (e.g. a proceedings' front matter) the title alone is not enough
        paper = (simplify_title(record.title), simplify_title(record.first_author)) if record.first_author else None
        if (doi and doi in seen_dois) or (paper and paper in seen_papers):
            duplicates.append(record)
            continue
        kept.append(record)
        if doi:
            seen_dois.add(doi)
        if paper:
            seen_papers.add(paper)
    return kept, duplicates


# Simplify the title of each article
# e.g. "{KAN}: Kolmogorov--Arnold Networks" -> "kan kolmogorov arnold networks"
def simplify_title(original_title: str) -> str:
    title = re.sub(r"\\[a-zA-Z]+", " ", original_title)  # LaTeX commands such as \textsc
    title = re.sub(r"\\.", "", title)  # LaTeX accents such as \" in {\"u}
    title = re.sub(r"[^a-zA-Z0-9]+", " ", title)  # punctuation, braces, dashes
    return title.lower().strip()


# compare titles
def are_titles_equal(t1: str, t2: str) -> bool:
    return simplify_title(t1) == simplify_title(t2)


# The citation keys of every work cited in the file: all \cite commands,
# ignoring lines that are commented out with %
def extract_key_from_text(path_to_file: str) -> tuple[list[str], int]:
    text = Path(path_to_file).read_text(encoding="utf-8")
    text = re.sub(r"(?<!\\)%.*", "", text)  # drop comments

    keys: list[str] = []
    for group in re.findall(r"\\cite[a-zA-Z]*\{([^}]*)\}", text):
        for key in group.split(","):
            key = key.strip()
            if key and key not in keys:
                keys.append(key)
    return (keys, len(keys))


# The title of each key in the .bib file, e.g. {"de2025time": "Time can invalidate algorithmic recourse"}
def read_titles_from_bib(path_to_bib: str, keys: list[str]) -> dict[str, str]:
    text = Path(path_to_bib).read_text(encoding="utf-8")
    titles = {}
    for key in keys:
        entry = re.search(r"@\w+\s*\{\s*" + re.escape(key) + r"\s*,", text)
        if entry is None:
            continue  # cited but not in the .bib
        field = re.compile(r"\btitle\s*=\s*\{", re.IGNORECASE).search(text, entry.end())
        # the title ends at the brace that closes the one after "title = "
        depth, start = 1, field.end()
        position = start
        while depth > 0:
            depth += {"{": 1, "}": -1}.get(text[position], 0)
            position += 1
        titles[key] = text[start:position - 1]
    return titles


# How many of the existing references (titles) are among the query's results
def count_match_papers(existing_references: list[str], query_references: list[Citation]) -> int:
    found = {simplify_title(citation.title) for citation in query_references}
    return sum(1 for title in existing_references if simplify_title(title) in found)


# Every entry of a .bib file, in file order: one dict per entry, with its type, key and fields
# e.g. {"entry_type": "article", "key": "Kurtz202624", "title": "Counterfactual ...", "year": "2026", ...}
# ("entry_type", not "type": Scopus entries have a field of their own called type)
# A value may be written {in braces}, "in quotes" or bare (year = 2019).
def read_bib_entries(path_to_bib: Path) -> list[dict[str, str]]:
    text = Path(path_to_bib).read_text(encoding="utf-8-sig")
    entries = []
    # Scopus keys may contain spaces, e.g. "Van Looveren2020", so a key runs up to the comma
    for header in re.finditer(r"@(\w+)\s*\{([^,\n]+),", text):
        entry = {"entry_type": header.group(1).lower(), "key": header.group(2).strip()}
        position = header.end()
        while True:
            field = re.compile(r"\s*(\w+)\s*=\s*").match(text, position)
            if field is None:
                break  # reached the "}" that closes the entry
            value, position = _read_bib_value(text, field.end())
            entry[field.group(1).lower()] = value
            position = re.compile(r"\s*,?").match(text, position).end()
        entries.append(entry)
    return entries


# One field value that starts at `start`; returns the value and where it ends
def _read_bib_value(text: str, start: int) -> tuple[str, int]:
    if text[start] == '"':
        end = text.index('"', start + 1)
        return text[start + 1:end], end + 1
    if text[start] != "{":
        bare = re.compile(r"[^,}\s]+").match(text, start)
        return bare.group(0), bare.end()
    depth, position = 1, start + 1
    while depth > 0:
        depth += {"{": 1, "}": -1}.get(text[position], 0)
        position += 1
    return text[start + 1:position - 1], position
