"""Neural model choices for single-modality and multimodal SEED experiments."""

from __future__ import annotations

import torch
from torch import nn

from .data import EEG_DIM, EYE_DIM


def _encoder(input_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
    )


class SingleModalMLP(nn.Module):
    """A shared MLP baseline used fairly for either EEG or eye features."""

    def __init__(self, modality: str, hidden_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        if modality not in {"eeg", "eye"}:
            raise ValueError("SingleModalMLP requires modality='eeg' or modality='eye'.")
        self.modality = modality
        input_dim = EEG_DIM if modality == "eeg" else EYE_DIM
        self.encoder = _encoder(input_dim, hidden_dim, dropout)
        self.classifier = nn.Linear(hidden_dim, 3)

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.classifier(self.encoder(features[self.modality]))


class EarlyFusionMLP(nn.Module):
    """Basic multimodal baseline that concatenates standardized raw features."""

    def __init__(self, hidden_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.encoder = _encoder(EEG_DIM + EYE_DIM, hidden_dim, dropout)
        self.classifier = nn.Linear(hidden_dim, 3)

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        fused = torch.cat([features["eeg"], features["eye"]], dim=1)
        return self.classifier(self.encoder(fused))


class GatedFusionNetwork(nn.Module):
    """Improved two-branch model that learns sample-specific modality weights."""

    def __init__(self, hidden_dim: int = 128, dropout: float = 0.3) -> None:
        super().__init__()
        self.eeg_encoder = _encoder(EEG_DIM, hidden_dim, dropout)
        self.eye_encoder = _encoder(EYE_DIM, hidden_dim, dropout)
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        eeg_embedding = self.eeg_encoder(features["eeg"])
        eye_embedding = self.eye_encoder(features["eye"])
        gate = self.gate(torch.cat([eeg_embedding, eye_embedding], dim=1))
        fused = gate * eeg_embedding + (1.0 - gate) * eye_embedding
        return self.classifier(fused)


def build_model(
    modality: str, fusion: str, hidden_dim: int = 128, dropout: float = 0.3
) -> nn.Module:
    if modality in {"eeg", "eye"}:
        return SingleModalMLP(modality=modality, hidden_dim=hidden_dim, dropout=dropout)
    if fusion == "early":
        return EarlyFusionMLP(hidden_dim=hidden_dim, dropout=dropout)
    if fusion == "gated":
        return GatedFusionNetwork(hidden_dim=hidden_dim, dropout=dropout)
    raise ValueError(f"Unsupported fusion method: {fusion}")
