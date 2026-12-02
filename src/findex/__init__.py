"""findex: a full-text search engine with BM25 ranking and crash-safe segments."""

from .analysis import tokenize
from .index import Index
from .query import QuerySyntaxError, parse_query

__version__ = "0.0.1"
__all__ = ["Index", "QuerySyntaxError", "parse_query", "tokenize"]
