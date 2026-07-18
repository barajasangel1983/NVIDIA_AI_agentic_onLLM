from time import sleep


def not_implemented_gen(state):
    for letter in "Chain Not Implemented. Enter with no inputs or interrupt execution to exit":
        yield letter
        sleep(0.005)


def print_history(state: dict) -> None:
    if state.get("messages"):
        for role, msg in state.get("messages"):
            if role == "ai":
                print("[Agent]: ", end="")
            if role == "user":
                print("[User]: ", end="")
            for letter in msg:
                print(letter, end="")
                sleep(0.005)
            print()


def chat_with_chain(state: dict | None = None, chain=not_implemented_gen) -> None:
    """Terminal chat loop over an LCEL chain (prompt | llm | parser). Ctrl-C or a blank line exits."""
    state = state or {}
    assert isinstance(state, dict)
    state["messages"] = state.get("messages", [])
    print_history(state)
    while True:
        try:
            human_msg = input("\n[Human]:")
            if not human_msg.strip():
                break
            agent_msg = ""
            state["messages"] += [("user", human_msg)]
            print("\n[Agent]: ", end="")
            for token in getattr(chain, "stream", chain)(state):
                agent_msg += token
                print(str(getattr(token, "content", token)), end="", flush=True)
            state["messages"] += [("ai", agent_msg)]
        except KeyboardInterrupt:
            print("KeyboardInterrupt")
            break
