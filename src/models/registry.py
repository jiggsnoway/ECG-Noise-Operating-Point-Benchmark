"""Model factory. Default sizes chosen to sit within the 1-5 M parameter band (Phase 0 protocol)."""
from __future__ import annotations

from .bilstm import BiLSTM
from .ecg_mamba import ECGBiMamba
from .ecg_mamba2 import ECGBiMamba2
from .resnet1d import ResNet1d18
from .s4d import S4DClassifier
from .tcn import TCN
from .transformer1d import Transformer1d

MODELS = {
    "resnet1d18": ResNet1d18,
    "bilstm": BiLSTM,
    "tcn": TCN,
    "transformer1d": Transformer1d,
    "s4d": S4DClassifier,
    "bimamba": ECGBiMamba,      # Mamba-1 selective scan (pure PyTorch, chunked)
    "bimamba2": ECGBiMamba2,    # Mamba-2 / SSD (pure PyTorch, matmul-based) - proposed for Phase 2
}


def build_model(name: str, **kwargs):
    return MODELS[name](**kwargs)
