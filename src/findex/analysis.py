"""Text analysis: turn a document into the list of terms that get indexed.

The default analyzer follows SQLite FTS5's `unicode61` tokenizer (case folding, diacritics
removed, every non-alphanumeric character is a separator), because FTS5 is the reference
the ranking is tested against.
"""

from __future__ import annotations

import unicodedata


def _strip_diacritics(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _is_token_char(ch: str) -> bool:
    cat = unicodedata.category(ch)
    # unicode61 treats letters, numbers and the "Co" private-use category as token characters.
    return cat[0] in "LN" or cat == "Co"


def tokenize(text: str) -> list[tuple[str, int]]:
    """Return (term, position) pairs. Positions count tokens, starting at 0."""
    out: list[tuple[str, int]] = []
    buf: list[str] = []
    for ch in text:
        if _is_token_char(ch):
            buf.append(ch)
        elif buf:
            out.append(("".join(buf), len(out)))
            buf = []
    if buf:
        out.append(("".join(buf), len(out)))
    return [(normalize_term(t), pos) for t, pos in out]


def normalize_term(term: str) -> str:
    return _strip_diacritics(term).lower()
