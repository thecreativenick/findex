# findex

A full-text search engine in pure Python, built like Lucene: immutable on-disk segments,
background merging, crash-safe commits and BM25 ranking. Results and scores are checked
against SQLite's FTS5 on the same documents.

## Status

Early scaffold. Done so far:

- An analyzer that follows FTS5's `unicode61` tokenizer (case folding, diacritics removed,
  every non-alphanumeric character a separator).
- A query language (FTS5 subset): implicit AND, `OR`, `NOT`, `"phrases"` and parentheses,
  with FTS5's precedence.
- An in-memory inverted index with positions, phrase matching, updates and deletes.
- BM25 with FTS5's exact formula (including its idf floor). Scores match `bm25()` from
  SQLite to 1e-9 on randomly generated corpora and queries.

## Planned milestones

1. On-disk segments: sorted term dictionary with a sparse index, delta + varint encoded
   postings and positions, skip lists for fast AND.
2. Commits and crash safety: an atomic segment manifest with fsync, deletes as tombstone
   bitmaps, and a test that kills the writer at random points and checks the index.
3. Tiered segment merging in a background thread while searches keep running.
4. Prefix and fuzzy queries (Levenshtein automata), highlighting with snippets.
5. A localhost search page and an HTTP API, with live indexing of a folder of text files.

## Success bar

On a 1-million-document generated corpus, the top 100 results and scores of 1,000 random
queries match FTS5, typical queries answer in under 50 ms, and no committed document is ever
lost when the writer is killed at a random point.

## Development

```bash
pip install -e .[dev]
pytest
```
