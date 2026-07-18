from copy import deepcopy

from langgraph.types import Command


def stream_app(app_stream, initial_input=None, verbose: bool = False):
    """Token-streaming generator over a compiled graph's `.stream(..., stream_mode=[...])` output.

    Local replacement for the NVIDIA-course `stream_from_app`, which pushed
    updates to an `lg_viz` visualization service that only exists inside the
    DLI container. This version only ever prints/yields locally and resolves
    `interrupt()` calls via `input()`.
    """
    seen_metas: dict = {}
    input_buffer = deepcopy([initial_input if initial_input is not None else {"messages": []}])

    while input_buffer:
        for mode, chunk in app_stream(input_buffer.pop(), stream_mode=["values", "messages", "updates", "debug"]):
            if mode == "messages":
                chunk, meta = chunk
                if meta.get("checkpoint_ns") not in seen_metas:
                    caller_node = meta.get("langgraph_node")
                    yield f"[{caller_node.title()}]: "
                seen_metas[meta.get("checkpoint_ns")] = meta
                if chunk.content:
                    yield chunk.content
            elif mode == "values" and verbose:
                print("[value]", chunk, flush=True)
            elif mode == "updates":
                if verbose:
                    print("[update]", chunk, flush=True)
                if "__interrupt__" in chunk and chunk.get("__interrupt__"):
                    prompt = chunk.get("__interrupt__")[0].value
                    user_input = input(f"\n{prompt} ")
                    yield f"\n[User]: {user_input}\n"
                    input_buffer.append(Command(resume=user_input))
            elif mode == "debug" and verbose:
                print("[debug]", chunk, flush=True)


def run_interactive_loop(app, config, initial_input=None, on_ai_message=None):
    """Drive a compiled graph as a plain terminal REPL using `stream_mode="updates"` + interrupts.

    Simpler alternative to `stream_app` for graphs that don't need
    token-by-token streaming, just turn-by-turn AI messages (the pattern
    used directly in the retriever notebook's local execution loop).
    """
    on_ai_message = on_ai_message or (lambda content: print(f"\nAssistant: {content}"))
    current_input = initial_input if initial_input is not None else {}

    while True:
        interrupted = False
        for event in app.stream(current_input, config=config, stream_mode="updates"):
            for node_name, node_output in event.items():
                if node_name == "__interrupt__":
                    interrupted = True
                    break
                if isinstance(node_output, dict):
                    for message in node_output.get("messages", []):
                        if getattr(message, "type", None) == "ai":
                            on_ai_message(message.content)
            if interrupted:
                break

        if not interrupted:
            break

        user_input = input("\nUser: ")
        current_input = Command(resume=user_input)
