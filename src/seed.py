"""Deterministic seeding across Python, NumPy, PyTorch, and cuDNN."""

import os
import random
import numpy as np


def set_seed(seed: int, use_torch: bool = True) -> None:
    """Seed Python, NumPy, and (when needed) PyTorch (CPU + CUDA) with deterministic cuDNN settings."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    if not use_torch:
        return
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def make_torch_generator(seed: int):
    """Return a seeded torch.Generator for reproducible DataLoader shuffling."""
    import torch

    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def seed_worker(worker_id: int) -> None:
    """Deterministic worker_init_fn for multi-worker DataLoaders."""
    import torch

    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
