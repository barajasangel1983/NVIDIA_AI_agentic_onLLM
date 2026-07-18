from langgraph.constants import END
from langgraph.types import Command, interrupt


def make_user_node(goto: str = "agent", prompt: str = "[User]:"):
    """Node that pauses the graph (via `interrupt`) to collect the next human message."""

    def user(state):
        answer = interrupt(prompt)
        return Command(update={"messages": [("user", answer)]}, goto=goto)

    return user


def make_llm_node(llm, stop_words: tuple[str, ...] = ("stop",), loop_goto: str = "start"):
    """Node that invokes `llm` on the running message history, looping back unless a stop word is seen.

    A message containing any of `stop_words` (case-sensitive substring match,
    matching the notebooks' convention) ends the turn instead of routing to `loop_goto`.
    """

    def agent(state, config=None):
        messages = state.get("messages") or []
        if not messages or not getattr(messages[-1], "content", messages[-1]):
            return {}
        response = llm.invoke(messages, config=config)
        update = {"messages": [response]}
        last_content = messages[-1].content if hasattr(messages[-1], "content") else messages[-1]
        if any(word in last_content for word in stop_words):
            return update
        return Command(update=update, goto=loop_goto)

    return agent


def make_router_node(stop_predicate, continue_goto: str, counter_key: str = "interactions"):
    """Node that ends the graph when `stop_predicate(state)` is true, otherwise loops to `continue_goto`."""

    def route(state, config=None):
        if stop_predicate(state):
            return {counter_key: 1}  # implicit goto=END
        return Command(update={counter_key: 1}, goto=continue_goto)

    return route
