import pytest

from src.tools.calculator import calculate
from src.tools.registry import get_default_toolbank


@pytest.mark.parametrize(
    "op, a, b, expected",
    [
        ("add", 2, 3, 5),
        ("subtract", 5, 3, 2),
        ("multiply", 4, 3, 12),
        ("divide", 10, 2, 5),
        ("power", 2, 3, 8),
    ],
)
def test_calculate(op, a, b, expected):
    assert calculate.invoke({"thought_process": [], "tool": op, "a": a, "b": b}) == expected


def test_default_toolbank_has_expected_tools():
    names = {tool.name for tool in get_default_toolbank()}
    assert names == {"search_internet", "search_knowledge", "calculate", "execute_python", "random_choice"}
