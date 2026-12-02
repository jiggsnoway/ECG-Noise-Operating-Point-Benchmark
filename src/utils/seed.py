"""Deterministic seeding."""
from __future__ import annotations

import os
import random

import numpy as np
import torch

CORE_SEEDS = (42, 123, 456)


def seed_everything(seed: int, deterministic: bool = True) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    g = torch.Generator()
    g.manual_seed(seed)
    return g
