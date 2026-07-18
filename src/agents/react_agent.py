from langchain.agents import create_agent

from src.memory.checkpointer import get_checkpointer
from src.models.llm import get_llm


def build_react_agent(llm=None, tools=None, system_prompt: str | None = None, checkpointer=None):
    """Build a modern tool-calling agent (LangGraph-backed `create_agent`, not the legacy AgentExecutor/ReAct pattern).

    Returns the compiled graph. Pair it with `src.memory.checkpointer.make_thread_config`
    to give each conversation its own persisted thread.
    """
    return create_agent(
        model=llm or get_llm(),
        tools=tools or [],
        system_prompt=system_prompt
        or (
            "You are a helpful AI assistant. Use the available tools when needed. "
            "Answer directly when the answer is already available from the conversation history."
        ),
        checkpointer=checkpointer or get_checkpointer(),
    )
