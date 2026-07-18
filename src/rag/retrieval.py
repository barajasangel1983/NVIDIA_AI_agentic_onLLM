from typing import Callable

from src.rag.reranker import CrossEncoderReranker
from src.schemas.research import Queries
from src.services.web_search import ddgs_text_search


def fulfill_queries(
    queries: Queries,
    semantic_search_fn: Callable[[str], list[str]],
    web_max_results: int = 4,
) -> set[str]:
    """Run every planned query against both the web and local semantic search, merged into one deduped pool.

    `semantic_search_fn(query) -> list[str]` is left pluggable (vector store,
    CrossEncoder-only search, etc.) rather than hardcoded, since the notebooks
    swap this out per use-case.
    """
    web_queries = queries.web_search_queries + queries.big_questions
    sem_queries = queries.semantic_queries + queries.big_questions

    def web_search(query: str) -> list[str]:
        return [
            f"{r.get('body')} [Snippet found from '{r.get('title')}' ({r.get('href')})]"
            for r in ddgs_text_search(query, max_results=web_max_results)
        ]

    web_retrievals = [web_search(q) for q in web_queries]
    sem_retrievals = [semantic_search_fn(q) for q in sem_queries]
    return set(sum(web_retrievals + sem_retrievals, []))


def filter_retrieval(
    reranker: CrossEncoderReranker,
    queries: Queries,
    new_retrievals: set[str] | list[str],
    existing_retrievals: set[str] | None = None,
    k: int = 5,
) -> list[str]:
    """Global rerank across all merged web+semantic retrievals, deduped against context already gathered."""
    existing_retrievals = existing_retrievals or set()
    candidates = [r for r in new_retrievals if r not in existing_retrievals]
    if not candidates:
        return []

    combined_query = "\n".join(queries.big_questions + queries.semantic_queries + queries.web_search_queries)
    return reranker.rerank(combined_query, candidates, k=k)
