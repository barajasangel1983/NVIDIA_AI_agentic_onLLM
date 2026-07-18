import operator
from typing import Annotated, Optional

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class ChatState(TypedDict):
    """Baseline graph state for a conversational agent: messages plus an interaction counter.

    `messages` uses the `add_messages` reducer (append, don't replace).
    `interactions` uses `operator.add` (sum updates instead of overwriting).
    Extend this TypedDict per use-case (e.g. add `context: Annotated[set, ...]`
    for a RAG graph) rather than repeating the whole class from scratch.
    """

    messages: Annotated[list, add_messages]
    interactions: Annotated[int, operator.add]
    extra_kwargs: Optional[dict]


def get_nth_message(state, n: int = -1) -> str:
    """Safely read a message's content by index, returning '' if the state/messages are empty."""
    try:
        return state.get("messages")[n].content
    except Exception:
        return ""
