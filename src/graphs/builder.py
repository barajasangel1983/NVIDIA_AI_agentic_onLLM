from langgraph.constants import START
from langgraph.graph import StateGraph

from src.graphs.nodes import make_llm_node, make_user_node
from src.graphs.state import ChatState
from src.memory.checkpointer import get_checkpointer
from src.models.llm import get_llm


def build_chat_graph(llm=None, checkpointer=None):
    """Assemble the standard start -> user (interrupt) -> agent (llm) -> loop graph used across the course notebooks.

    Returns the compiled app. Use `src.graphs.streaming.run_interactive_loop`
    or `src.graphs.streaming.stream_app` to drive it.
    """
    llm = llm or get_llm()

    builder = StateGraph(ChatState)
    builder.add_node("start", lambda state: {})
    builder.add_node("user", make_user_node(goto="agent"))
    builder.add_node("agent", make_llm_node(llm, loop_goto="start"))
    builder.add_edge(START, "start")
    builder.add_edge("start", "user")

    return builder.compile(checkpointer=checkpointer or get_checkpointer())
