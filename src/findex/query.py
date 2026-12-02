"""Query language, a subset of FTS5's syntax.

    quick brown          both terms (implicit AND)
    quick OR fox         either
    quick NOT lazy       left side without right side
    "brown fox"          phrase: terms in consecutive positions
    (a OR b) c           grouping

Precedence, as in FTS5: NOT binds tightest, then AND, then OR.
"""

from __future__ import annotations

from dataclasses import dataclass

from .analysis import tokenize


class QuerySyntaxError(ValueError):
    pass


@dataclass(frozen=True)
class Phrase:
    terms: tuple[str, ...]  # a single-term phrase is a plain term


@dataclass(frozen=True)
class And:
    left: object
    right: object


@dataclass(frozen=True)
class Or:
    left: object
    right: object


@dataclass(frozen=True)
class Not:
    left: object
    right: object


def _lex(text: str) -> list[tuple[str, str]]:
    toks: list[tuple[str, str]] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif ch in "()":
            toks.append((ch, ch))
            i += 1
        elif ch == '"':
            j = text.find('"', i + 1)
            if j < 0:
                raise QuerySyntaxError("unterminated phrase")
            toks.append(("phrase", text[i + 1:j]))
            i = j + 1
        else:
            j = i
            while j < n and not text[j].isspace() and text[j] not in '()"':
                j += 1
            word = text[i:j]
            toks.append((word, word) if word in ("AND", "OR", "NOT") else ("word", word))
            i = j
    return toks


def parse_query(text: str):
    toks = _lex(text)
    pos = 0

    def peek():
        return toks[pos][0] if pos < len(toks) else None

    def take():
        nonlocal pos
        pos += 1
        return toks[pos - 1]

    def or_expr():
        node = and_expr()
        while peek() == "OR":
            take()
            node = Or(node, and_expr())
        return node

    def and_expr():
        node = not_expr()
        while peek() in ("AND", "word", "phrase", "("):
            if peek() == "AND":
                take()
            node = And(node, not_expr())
        return node

    def not_expr():
        node = primary()
        while peek() == "NOT":
            take()
            node = Not(node, primary())
        return node

    def primary():
        kind = peek()
        if kind is None:
            raise QuerySyntaxError("query ended where a term was expected")
        if kind == "(":
            take()
            node = or_expr()
            if peek() != ")":
                raise QuerySyntaxError("missing ')'")
            take()
            return node
        if kind in ("word", "phrase"):
            terms = tuple(t for t, _ in tokenize(take()[1]))
            if not terms:
                raise QuerySyntaxError("empty term")
            return Phrase(terms)
        raise QuerySyntaxError(f"unexpected {kind!r}")

    node = or_expr()
    if pos != len(toks):
        raise QuerySyntaxError(f"unexpected {toks[pos][1]!r}")
    return node


def phrases(node) -> list[Phrase]:
    """Every phrase that contributes to the score (those under NOT's right side do not)."""
    if isinstance(node, Phrase):
        return [node]
    if isinstance(node, Not):
        return phrases(node.left)
    return phrases(node.left) + phrases(node.right)
