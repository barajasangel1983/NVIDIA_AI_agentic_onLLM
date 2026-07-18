from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the local Ollama-backed agentic stack.

    All notebooks should pull model/endpoint config from here instead of
    redefining `ChatOpenAI(...)` inline, so switching models or endpoints
    is a one-line change.
    """

    model_config = SettingsConfigDict(env_prefix="AGENTIC_", env_file=".env", extra="ignore")

    llm_model: str = "qwen3:8b"
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_temperature: float = 0.2

    embedding_model: str = "nomic-embed-text"

    reranker_model: str = "BAAI/bge-reranker-base"
    reranker_device: str | None = None  # None -> auto-detect cuda/cpu

    tokenizer_path: str = "tokenizer.json"


settings = Settings()
