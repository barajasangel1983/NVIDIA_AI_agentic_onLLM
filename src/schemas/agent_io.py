from typing import Any, Dict, List, Literal

from pydantic import BaseModel, Field


class AgentResponse(BaseModel):
    """Structured turn produced by a persona agent in a multi-agent conversation.

    `route` drives LangGraph routing directly, so this schema doubles as
    both the LLM output contract and the graph's edge-selection signal.
    """

    speaker: Literal["option1", "option2"] = Field(description="Who are you responding as?")
    response: List[str] = Field(description="Response to contribute to the conversation")
    route: Literal["option1", "option2"] = Field(description="A choice of the next person")

    @classmethod
    def get_default(cls) -> "AgentResponse":
        return cls(speaker="option1", response=[], route="option1")

    @classmethod
    def get_finite_schema(cls, key_options: Dict[str, List[str]]) -> Dict[str, Any]:
        """Narrow the `speaker`/`route` enums to the roles actually present in a conversation."""
        schema = cls.model_json_schema()
        for key, options in key_options.items():
            if "enum" in schema["properties"].get(key, {}):
                schema["properties"][key]["enum"] = options
            if "items" in schema["properties"].get(key, {}):
                schema["properties"][key]["items"] = {"enum": options, "type": "string"}
        return schema
