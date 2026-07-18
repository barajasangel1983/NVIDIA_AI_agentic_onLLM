from typing import List, Literal

from langchain.tools import tool


@tool
def calculate(
    thought_process: List[str],
    tool: Literal["add", "subtract", "multiply", "divide", "power"],
    a: float,
    b: float,
) -> float:
    """Perform a basic arithmetic operation on a and b. Requires both arguments."""
    if tool == "add":
        return a + b
    if tool == "subtract":
        return a - b
    if tool == "multiply":
        return a * b
    if tool == "divide":
        return a / b
    if tool == "power":
        return a**b
