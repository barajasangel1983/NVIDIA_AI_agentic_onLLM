from src.schemas.agent_io import AgentResponse
from src.schemas.research import Queries
from src.schemas.structured_output import SCHEMA_HINT, get_schema_hint


def test_agent_response_default():
    default = AgentResponse.get_default()
    assert default.speaker == "option1"
    assert default.route == "option1"
    assert default.response == []


def test_agent_response_finite_schema_narrows_enum():
    schema = AgentResponse.get_finite_schema({"route": ["Teacher", "Student", "End"]})
    assert schema["properties"]["route"]["enum"] == ["Teacher", "Student", "End"]


def test_queries_schema_roundtrip():
    q = Queries(big_questions=["a"], semantic_queries=["b"], web_search_queries=["c"])
    assert q.model_dump() == {"big_questions": ["a"], "semantic_queries": ["b"], "web_search_queries": ["c"]}


def test_schema_hint_is_escaped_for_format():
    hint = SCHEMA_HINT.format(schema_hint="{}")
    assert "{}" in hint


def test_get_schema_hint_escapes_braces():
    hint = get_schema_hint(Queries)
    # Curly braces from the JSON schema must be doubled so the string is safe
    # to embed inside another .format()/f-string template.
    assert "{{" in hint
