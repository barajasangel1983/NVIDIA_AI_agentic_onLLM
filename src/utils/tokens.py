from typing import Callable

from src.config import settings


def get_token_counter(tokenizer_path: str | None = None) -> Callable[[str], int]:
    """Return a `text -> token count` function backed by the local Llama tokenizer.json.

    Character count is not token count; use this before stuffing context into
    a prompt to see how much of the context window it actually consumes.
    """
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=tokenizer_path or settings.tokenizer_path,
        clean_up_tokenization_spaces=True,
    )

    def token_len(text: str) -> int:
        return len(tokenizer.encode(text=text))

    return token_len
