from src.rag.loaders import build_context_string, default_stringify
from src.rag.retrieval import fulfill_queries
from src.schemas.research import Queries


def test_default_stringify_joins_values():
    text = default_stringify({"name": "Workshop A", "description": "Learn things"})
    assert "Workshop A" in text
    assert "Learn things" in text


def test_build_context_string_concatenates_records():
    records = [{"name": "A"}, {"name": "B"}]
    text = build_context_string(records)
    assert "A" in text and "B" in text


def test_fulfill_queries_merges_web_and_semantic(monkeypatch):
    def fake_web_search(query, max_results=4):
        return [{"body": f"body for {query}", "title": "t", "href": "http://x"}]

    monkeypatch.setattr("src.rag.retrieval.ddgs_text_search", fake_web_search)

    queries = Queries(big_questions=["big"], semantic_queries=["sem"], web_search_queries=["web"])
    result = fulfill_queries(queries, semantic_search_fn=lambda q: [f"sem-result-{q}"])

    assert any("sem-result-sem" in r for r in result)
    assert any("body for web" in r for r in result)
