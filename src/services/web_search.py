from ddgs import DDGS


def ddgs_text_search(query: str, max_results: int = 5) -> list:
    """Thin wrapper around DDGS().text() so callers don't import the search library directly.

    The NVIDIA course used a `ddg_cache` module (caching/fallback/summarization)
    that only exists inside the DLI container. This is the direct, local
    equivalent: no caching, no retries, just the search call.
    """
    return DDGS().text(query, max_results=max_results)
