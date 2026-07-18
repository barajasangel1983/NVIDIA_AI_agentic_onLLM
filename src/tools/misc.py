from typing import List

import numpy as np
from langchain.tools import tool


@tool
async def random_choice(options: List[str], num_samples: int = 1, probs: List[float] = []):
    """Return random option(s) sampled from the given probability distribution over options."""
    if not len(probs):
        probs = [1 / len(options)] * len(options)
    return np.random.choice(options, num_samples, probs)
