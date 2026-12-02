import random
import sqlite3

import pytest

from findex import Index, QuerySyntaxError, parse_query, tokenize

WORDS = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango").split()


def fts5_available():
    try:
        sqlite3.connect(":memory:").execute("CREATE VIRTUAL TABLE t USING fts5(body)")
        return True
    except sqlite3.OperationalError:
        return False


needs_fts5 = pytest.mark.skipif(not fts5_available(), reason="sqlite3 built without FTS5")


def test_tokenizer_like_unicode61():
    assert tokenize("Héllo, WORLD! naïve_café 3.14") == [
        ("hello", 0), ("world", 1), ("naive", 2), ("cafe", 3), ("3", 4), ("14", 5)]


def test_query_parser_precedence():
    q = parse_query('a OR b c NOT d "e f"')
    # OR is loosest: a OR ((b AND (c NOT d)) AND "e f")
    assert type(q).__name__ == "Or"
    assert type(q.right).__name__ == "And"
    for bad in ['"open', "a OR", "(a b", "a )", "NOT"]:
        with pytest.raises(QuerySyntaxError):
            parse_query(bad)


def build(docs):
    idx = Index()
    for i, d in enumerate(docs, 1):
        idx.add(i, d)
    return idx


def test_boolean_and_phrase_matching():
    idx = build(["the quick brown fox", "the lazy brown dog", "quick quick fox brown",
                 "brown fox brown fox"])
    ids = lambda q: sorted(d for d, _ in idx.search(q))  # noqa: E731
    assert ids("quick") == [1, 3]
    assert ids("brown fox") == [1, 3, 4]
    assert ids('"brown fox"') == [1, 4]
    assert ids("quick OR dog") == [1, 2, 3]
    assert ids("brown NOT quick") == [2, 4]
    assert ids("(lazy OR quick) fox") == [1, 3]
    assert ids("zebra") == []
    assert idx.phrase_hits(parse_query('"brown fox"')) == {1: 1, 4: 2}


def test_update_and_delete_keep_stats_right():
    idx = build(["a b c", "b c d"])
    idx.add(1, "x y")
    assert idx.total_len == 5 and "a" not in idx.postings
    idx.delete(2)
    assert idx.n_docs == 1 and idx.total_len == 2 and "d" not in idx.postings


def fts5_scores(docs, query):
    con = sqlite3.connect(":memory:")
    con.execute("CREATE VIRTUAL TABLE t USING fts5(body)")
    con.executemany("INSERT INTO t(rowid, body) VALUES (?, ?)",
                    [(i, d) for i, d in enumerate(docs, 1)])
    rows = con.execute("SELECT rowid, bm25(t) FROM t WHERE t MATCH ? ORDER BY rank, rowid",
                       (query,)).fetchall()
    return [(r, -s) for r, s in rows]


@needs_fts5
@pytest.mark.parametrize("seed", range(10))
def test_bm25_matches_sqlite_fts5(seed):
    rng = random.Random(seed)
    # Skewed word frequencies so some terms are rare (positive idf) and some common.
    weights = [1 / (i + 1) for i in range(len(WORDS))]
    docs = [" ".join(rng.choices(WORDS, weights, k=rng.randint(3, 40))) for _ in range(300)]
    idx = build(docs)
    queries = [WORDS[rng.randrange(20)] for _ in range(3)]
    queries += [f"{rng.choice(WORDS)} {rng.choice(WORDS)}",
                f"{rng.choice(WORDS)} OR {rng.choice(WORDS)}",
                f'"{rng.choice(WORDS[:5])} {rng.choice(WORDS[:5])}"',
                f"{rng.choice(WORDS[:3])} NOT {rng.choice(WORDS[10:])}"]
    for q in queries:
        want = fts5_scores(docs, q)
        got = idx.search(q)
        # Same documents with the same scores (FTS5 may order exact ties differently).
        assert len(got) == len(want) > 0, q
        assert dict(got) == pytest.approx(dict(want), rel=1e-9), q
        assert [s for _, s in got] == sorted((s for _, s in got), reverse=True)
