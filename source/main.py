from utils import (
    count_match_papers,
    extract_key_from_text,
    load_config,
    read_scopus_csv,
    read_titles_from_bib,
    remove_duplicates,
    simplify_title,
)


def main() -> None:
    config = load_config()

    # 1. The papers cited in the literature review chapter
    keys, number_of_keys = extract_key_from_text(config["thesis"]["text"])
    titles = read_titles_from_bib(config["thesis"]["references_path"], keys)
    print(f"Papers cited in the literature review: {number_of_keys}")

    # 2. The records of the Scopus search (the query in config.toml), as exported from the website
    records = read_scopus_csv(config["data"]["scopus_export"])
    print(f"Records identified in Scopus: {len(records)}")

    # 3. Duplicates: the same paper indexed more than once (rule in utils.remove_duplicates)
    records, duplicates = remove_duplicates(records)
    print(f"Duplicates removed: {len(duplicates)}")

    # 4. Exclusion by document type: records that are not papers
    document_types = config["exclusion"]["document_types"]
    excluded_by_type = [r for r in records if r.document_type in document_types]
    records = [r for r in records if r not in excluded_by_type]
    print(f"Excluded, document type ({', '.join(document_types)}): {len(excluded_by_type)}")

    # 5. Exclusion by language. A record whose language Scopus does not know ("undefined")
    #    is not excluded automatically: it goes on to screening, where a person checks it.
    language = config["exclusion"]["language"]
    excluded = [r for r in records if r.has_known_language() and not r.is_written_in(language)]
    results = [r for r in records if r not in excluded]
    unknown = [r for r in results if not r.has_known_language()]
    print(f"Excluded, not in {language}: {len(excluded)}")
    print(f"Records left for screening: {len(results)} (of which {len(unknown)} with unknown language)")

    # 6. Which of the thesis papers are among them
    matches = count_match_papers(list(titles.values()), results)
    print(f"Thesis papers found by the query: {matches} of {number_of_keys}")

    found = {simplify_title(citation.title) for citation in results}
    print("Not found (these go under 'other methods'):")
    for key, title in titles.items():
        if simplify_title(title) not in found:
            print(f"  {key}: {title}")


if __name__ == "__main__":
    main()
