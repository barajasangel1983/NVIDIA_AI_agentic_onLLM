from langchain_openai import ChatOpenAI

from src.config import settings


def get_llm(**overrides) -> ChatOpenAI:
    """Return the local Ollama chat model, exposed through its OpenAI-compatible API.

    Pass overrides (e.g. model="qwen3:14b", temperature=0.0) to deviate
    from the configured defaults for a single call site.
    """
    return ChatOpenAI(
        model=overrides.pop("model", settings.llm_model),
        base_url=overrides.pop("base_url", settings.llm_base_url),
        api_key=overrides.pop("api_key", settings.llm_api_key),
        temperature=overrides.pop("temperature", settings.llm_temperature),
        **overrides,
    )


def get_embeddings(**overrides):
    """Return the local Ollama embedding model used by src/rag."""
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=overrides.pop("model", settings.embedding_model), **overrides)
