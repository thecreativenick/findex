"""An in-memory inverted index with positions, and BM25 ranking that matches FTS5.

This is the reference the on-disk segment format will be tested against later. For each
term it keeps a postings map {doc_id: [positions]}.

FTS5's bm25(), for each phrase P of the query (k1 = 1.2, b = 0.75):

    idf(P) = log((N - n(P) + 0.5) / (n(P) + 0.5)), or 1e-6 if that is <= 0
    score  = sum over P of idf(P) * f(P,D) * (k1 + 1) / (f(P,D) + k1 * (1 - b + b * |D| / avgdl))

where n(P) counts documents containing P, f(P,D) counts occurrences of P in D, and |D| is
D's length in tokens. FTS5 returns the negated score (lower is better); `search` returns
the positive score and sorts best first.
"""

from __future__ import annotations

import math
from collections import defaultdict

from .analysis import tokenize
from .query import And, Not, Or, Phrase, parse_query, phrases

K1 = 1.2
B = 0.75


class Index:
    def __init__(self):
        self.postings: dict[str, dict[int, list[int]]] = defaultdict(dict)
        self.doc_len: dict[int, int] = {}
        self.docs: dict[int, str] = {}
        self.total_len = 0

    def add(self, doc_id: int, text: str) -> None:
        if doc_id in self.docs:
            self.delete(doc_id)
        terms = tokenize(text)
        for term, pos in terms:
            self.postings[term].setdefault(doc_id, []).append(pos)
        self.doc_len[doc_id] = len(terms)
        self.docs[doc_id] = text
        self.total_len += len(terms)

    def delete(self, doc_id: int) -> None:
        text = self.docs.pop(doc_id)
        for term, _ in tokenize(text):
            plist = self.postings.get(term)
            if plist is not None:
                plist.pop(doc_id, None)
                if not plist:
                    del self.postings[term]
        self.total_len -= self.doc_len.pop(doc_id)

    @property
    def n_docs(self) -> int:
        return len(self.docs)

    # matching

    def phrase_hits(self, phrase: Phrase) -> dict[int, int]:
        """doc_id -> number of times the phrase occurs in it."""
        lists = [self.postings.get(t) for t in phrase.terms]
        if any(pl is None for pl in lists):
            return {}
        first, rest = lists[0], lists[1:]
        candidates = set(first)
        for pl in rest:
            candidates &= pl.keys()
        hits = {}
        for doc in candidates:
            later = [set(pl[doc]) for pl in rest]
            count = sum(1 for p in first[doc]
                        if all(p + i + 1 in s for i, s in enumerate(later)))
            if count:
                hits[doc] = count
        return hits

    def match(self, node) -> set[int]:
        if isinstance(node, Phrase):
            return set(self.phrase_hits(node))
        if isinstance(node, And):
            return self.match(node.left) & self.match(node.right)
        if isinstance(node, Or):
            return self.match(node.left) | self.match(node.right)
        if isinstance(node, Not):
            return self.match(node.left) - self.match(node.right)
        raise TypeError(node)

    # ranking

    def idf(self, n: int) -> float:
        v = math.log((self.n_docs - n + 0.5) / (n + 0.5))
        return v if v > 0 else 1e-6

    def search(self, query: str, limit: int | None = None) -> list[tuple[int, float]]:
        node = parse_query(query)
        docs = self.match(node)
        if not docs:
            return []
        avgdl = self.total_len / self.n_docs
        scores = dict.fromkeys(docs, 0.0)
        for ph in phrases(node):
            hits = self.phrase_hits(ph)
            idf = self.idf(len(hits))
            for doc in docs:
                f = hits.get(doc, 0)
                if f:
                    norm = K1 * (1 - B + B * self.doc_len[doc] / avgdl)
                    scores[doc] += idf * f * (K1 + 1) / (f + norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[:limit] if limit is not None else ranked
