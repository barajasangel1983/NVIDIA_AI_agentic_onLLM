import contextlib
import io
from typing import List, Literal

from langchain.tools import tool

LockedImports = Literal["import numpy as np; import pandas as pd; import math; import print"]


@tool
async def execute_python(user_question: List[str], context: List[str], imports: LockedImports, final_code: str):
    """Execute python code; anything printed to stdout is returned to the user.

    Runs unsandboxed. Only wire this tool into agents that operate in a
    trusted, human-in-the-loop context.
    """
    import math

    import numpy as np
    import pandas as pd

    with io.StringIO() as buf, contextlib.redirect_stdout(buf):
        try:
            exec(final_code, {"numpy": np, "np": np, "pandas": pd, "pd": pd, "math": math})
            return buf.getvalue()
        except Exception as e:
            return str(e)
