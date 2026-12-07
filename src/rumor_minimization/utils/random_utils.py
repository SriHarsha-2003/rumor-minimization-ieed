import random

import numpy as np


def set_seed(seed: int) -> None:
    """Set global random seeds."""
    random.seed(seed)
    np.random.seed(seed)


def get_rng(seed: int) -> np.random.Generator:
    """Create a reproducible NumPy random generator."""
    return np.random.default_rng(seed)
