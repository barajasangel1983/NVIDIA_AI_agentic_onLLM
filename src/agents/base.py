import ast
from typing import Any, Dict, List


class Agent:
    """Encapsulates one persona (role/backstory/directive) behind a prompt + LLM + structured-output call.

    A LangGraph node calls `agent(**state)` instead of calling the LLM
    directly; the Agent handles prompt construction, structured-output
    binding, and converting between the graph's global message format and
    the persona's own local view of the conversation.

    Do NOT store an Agent instance inside LangGraph state — it holds an
    LLM client (HTTP client, thread locks) that cannot be checkpointed/pickled.
    Keep Agent specs/instances outside the graph and look them up by role
    inside the node function instead.
    """

    def __init__(self, llm, prompt, role, routes, schema=None, **kwargs):
        self.llm = llm
        self.role = role
        self.prompt = prompt
        self.routes = routes
        self.schema = schema
        self.default_kwargs = {**kwargs, "role": self.role, "role_options": "/".join(self.routes)}

    def __call__(self, config=None, **kwargs):
        kwarg_pool = {**self.default_kwargs, **kwargs}
        global_inputs = kwarg_pool.get("messages")
        local_inputs = self._convert_to_local(**{**kwarg_pool, "messages": global_inputs})
        local_outputs = self._invoke_llm(**{**kwarg_pool, "messages": local_inputs})
        global_outputs = self._convert_to_global(**{**kwarg_pool, "messages": local_outputs})
        return global_outputs

    def _get_llm(self, **kwargs):
        if self.schema:
            if hasattr(self.schema, "get_finite_schema"):
                current_schema = self.schema.get_finite_schema(
                    {
                        "speaker": [self.role],
                        "route": [r for r in self.routes if r != self.role],
                    }
                )
            else:
                current_schema = getattr(self.schema, "model_json_schema", lambda: self.schema)()
            return self.llm.with_structured_output(schema=current_schema, strict=True)
        return self.llm

    def _invoke_llm(self, config=None, **kwargs):
        llm_inputs = self.prompt.invoke(kwargs)
        llm_output = self._get_llm(**kwargs).invoke(llm_inputs, config=config)
        return [llm_output]

    def _convert_to_local(self, messages: List[tuple], **kwargs) -> List[tuple]:
        dict_messages = self._convert_to_global(messages)
        roled_messages = [(v.get("speaker"), v.get("response")) for v in dict_messages]
        return [
            (
                "ai" if speaker == self.role else "user",
                f"[{speaker}] " + "\n".join(content) if isinstance(content, list) else content,
            )
            for speaker, content in roled_messages
        ]

    def _convert_to_global(self, messages, **kwargs) -> List[Dict[str, Any]]:
        outputs = []
        for msg in messages:
            if isinstance(msg, tuple):
                outputs.append({"speaker": msg[0], "response": msg[1]})
            elif isinstance(msg, dict):
                outputs.append(msg)
            elif isinstance(msg, str) or hasattr(msg, "content"):
                try:
                    outputs.append(ast.literal_eval(getattr(msg, "content", msg)))
                except (SyntaxError, ValueError) as e:
                    print(f"Error parsing response: {e}")
                    outputs.append({"speaker": "Unknown", "response": ["Error encountered"], "route": "End"})
            else:
                outputs.append({"speaker": "Unknown", "response": ["Error encountered"], "route": "End"})
        return outputs
