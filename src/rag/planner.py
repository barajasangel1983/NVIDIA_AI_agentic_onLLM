from src.schemas.research import Queries
from src.schemas.structured_output import SCHEMA_HINT


def plan_queries(llm, messages: list) -> Queries:
    """Ask the LLM to turn the conversation-so-far into a research plan (Queries) before retrieval.

    This is what separates "Agentic RAG" from naive RAG: the model decides
    *what* to look up, across semantic and web sources, instead of the raw
    user message being used verbatim as the search query.
    """
    if not messages:
        return Queries(big_questions=[], semantic_queries=[], web_search_queries=[])

    chat_msgs = [
        ("system", SCHEMA_HINT.format(schema_hint=Queries.model_json_schema())),
        (
            "user",
            "Current Conversation:\n" + "\n\n".join(f"[{msg.type}] {msg.content}" for msg in messages),
        ),
    ]
    schema_llm = llm.with_structured_output(schema=Queries.model_json_schema(), strict=True)
    return Queries(**schema_llm.invoke(chat_msgs))
