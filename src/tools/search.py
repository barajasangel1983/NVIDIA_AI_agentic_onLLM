from typing import List, Optional

from langchain.tools import tool

from src.services.web_search import ddgs_text_search


@tool
async def search_internet(
    user_question: str | List[str],
    context: Optional[List[str]] = None,
    final_query: Optional[str] = None,
):
    """Search the internet for answers using a search engine (DuckDuckGo)."""
    if not final_query:
        final_query = user_question if isinstance(user_question, str) else " ".join(user_question)
    return ddgs_text_search(final_query, max_results=5)


@tool
async def search_knowledge(
    user_question: str | List[str],
    context: Optional[List[str]] = None,
    final_query: Optional[str] = None,
):
    """Search local/ingested knowledge (chat history, common responses, directives) for answers.

    Placeholder fallback tool; wire this to src.rag.retrieval once a knowledge
    base is ingested for a given use-case.
    """
    return "No knowledge ingested. Respond in best-effort based on directive."
