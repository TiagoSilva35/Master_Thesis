from dataclasses import dataclass


@dataclass
class Citation:
    """One result of a Scopus search."""

    eid: str  # Scopus's own ID for the paper
    title: str
    doi: str | None
    year: int | None
    venue: str  # journal or conference
    document_type: str  # e.g. "Article", "Conference Paper"
    language: str = ""  # e.g. "English", "Chinese", "English; Chinese" or "undefined"
    first_author: str = ""  # surname only, e.g. "De Toni"; empty when Scopus lists no author

    @classmethod
    def from_scopus(cls, entry: dict) -> "Citation":
        """Build a Citation from one entry of the Scopus Search API answer."""
        cover_date = entry.get("prism:coverDate", "")  # e.g. "2021-06-01"
        return cls(
            eid=entry.get("eid", ""),
            title=entry.get("dc:title", ""),
            doi=entry.get("prism:doi"),
            year=int(cover_date[:4]) if cover_date[:4].isdigit() else None,
            venue=entry.get("prism:publicationName", ""),
            document_type=entry.get("subtypeDescription", ""),
        )

    @classmethod
    def from_scopus_csv(cls, row: dict) -> "Citation":
        """Build a Citation from one row of the CSV exported from the Scopus website."""
        year = row.get("Year", "")
        return cls(
            eid=row.get("EID", ""),
            title=row.get("Title", ""),
            doi=row.get("DOI") or None,
            year=int(year) if year.isdigit() else None,
            venue=row.get("Source title", ""),
            document_type=row.get("Document Type", ""),
            language=row.get("Language of Original Document", ""),
            # "De Toni, Giovanni (57221387905); Teso, ..." -> "De Toni"
            first_author=row.get("Author full names", "").split(";")[0].split(",")[0].strip(),
        )

    def is_written_in(self, language: str) -> bool:
        """True if the paper is in this language; a paper can list several, e.g. "English; Chinese"."""
        languages = [name.strip().lower() for name in self.language.split(";")]
        return language.lower() in languages

    def has_known_language(self) -> bool:
        return self.language.strip().lower() not in ("", "undefined")
