import json
from typing import Callable

import pandas as pd


def load_csv_records(path: str) -> list[dict]:
    """CSV -> list of JSON-like records, the first step of the manual-RAG pipeline (dataset_chat notebook)."""
    df = pd.read_csv(path)
    return json.loads(df.to_json(orient="records"))


def default_stringify(record: dict) -> str:
    """Turn a flat record dict into a natural-language paragraph an LLM reads better than raw JSON."""
    lines = [str(v) for v in record.values() if v is not None]
    return "\n\n".join(lines)


def stringify_record(record: dict, stringify_fn: Callable[[dict], str] | None = None) -> str:
    return (stringify_fn or default_stringify)(record)


def build_context_string(records: list[dict], stringify_fn: Callable[[dict], str] | None = None) -> str:
    """Concatenate every record's stringified form into one context blob for prompt injection.

    Only workable for small collections — this is "naive manual RAG", the
    baseline the retrieval pipeline in src/rag/retrieval.py replaces.
    """
    return "\n\n".join(stringify_record(r, stringify_fn) for r in records)
