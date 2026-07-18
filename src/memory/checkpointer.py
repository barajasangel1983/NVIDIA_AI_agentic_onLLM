import uuid

from langgraph.checkpoint.memory import InMemorySaver


def get_checkpointer():
    """In-memory checkpointer for local dev. Swap for a Postgres/Redis/SQLite saver in production."""
    return InMemorySaver()


def make_thread_config(thread_id: str | None = None, recursion_limit: int | None = None) -> dict:
    """Build the `config` dict LangGraph needs to resume a specific conversation thread."""
    config: dict = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    if recursion_limit is not None:
        config["recursion_limit"] = recursion_limit
    return config
