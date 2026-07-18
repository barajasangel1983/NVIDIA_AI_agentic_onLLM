from typing import List

from pydantic import BaseModel, Field


class Queries(BaseModel):
    """Research plan produced before retrieval: what to look up, and where."""

    big_questions: List[str] = Field(description="Outstanding questions that need research, in natural language")
    semantic_queries: List[str] = Field(
        description="Questions (3 or more) to ask an expert to get more info to help, expressed in different ways."
    )
    web_search_queries: List[str] = Field(
        description="Questions (3 or more) that will be sent over to a web-based search engine to gather info."
    )
