from langchain_core.prompts import ChatPromptTemplate

from src.schemas.structured_output import SCHEMA_HINT


def build_persona_prompt() -> ChatPromptTemplate:
    """Shared system prompt for multi-agent persona conversations (role/backstory/directive + schema hint).

    Used with `Agent` (src/agents/base.py): each persona fills in its own
    `role`, `backstory`, `directive`, and `role_options` at call time.
    """
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are {role}. {backstory}"
                "\nThe following people are in the room: {role_options}."
                f" {{directive}}\n{SCHEMA_HINT}",
            ),
            ("placeholder", "{messages}"),
        ]
    )


def build_context_chat_prompt(
    system_role: str = "You are a helpful assistant.",
    reinforcement: str = "Thank you. I will not restart the conversation and will abide by the context.",
) -> ChatPromptTemplate:
    """Chat prompt that pins a block of external context (RAG, dataset text, ...) ahead of the conversation."""
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                f"{system_role} Please help to answer user questions based on the given context."
                " The first message is your context. Restart from there, and strongly rely on it as your"
                " knowledge base. Do not refer to your 'context' as 'context'.",
            ),
            ("user", "<context>\n{context}</context>"),
            ("ai", reinforcement),
            ("placeholder", "{messages}"),
        ]
    )
