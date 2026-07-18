from src.tools.calculator import calculate
from src.tools.misc import random_choice
from src.tools.python_exec import execute_python
from src.tools.search import search_internet, search_knowledge


def get_default_toolbank() -> list:
    """The standard demo toolbank used across the tools/react-agent notebooks."""
    return [search_internet, search_knowledge, calculate, execute_python, random_choice]
