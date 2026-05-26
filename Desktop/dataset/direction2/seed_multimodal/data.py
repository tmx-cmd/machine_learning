"""Data loading and leakage-aware splitting for the SEED multimodal features."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

Modality = Literal["eeg", "eye", "multimodal"]
BAND_ORDER = ("delta", "theta", "alpha", "beta", "gamma")
EEG_DIM = 62 * len(BAND_ORDER)
EYE_DIM = 33


@dataclass
class FeatureSplit:
    eeg: np.ndarray | None
    eye: np.ndarray | None
    labels: np.ndarray
    recordings: np.ndarray

    def __len__(self) -> int:
        return int(self.labels.shape[0])


@dataclass
class PreparedData:
    train: FeatureSplit
    valid: FeatureSplit
    test: FeatureSplit
    sessions: list[int]
    subject: int
    val_session: int
    modality: Modality


class SeedDataset(Dataset):
    def __init__(self, split: FeatureSplit, modality: Modality) -> None:
        self.modality = modality
        self.labels = torch.from_numpy(split.labels).long()
        self.eeg = torch.from_numpy(split.eeg).float() if split.eeg is not None else None
        self.eye = torch.from_numpy(split.eye).float() if split.eye is not None else None

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        features: dict[str, torch.Tensor] = {}
        if self.modality in ("eeg", "multimodal"):
            assert self.eeg is not None
            features["eeg"] = self.eeg[index]
        if self.modality in ("eye", "multimodal"):
            assert self.eye is not None
            features["eye"] = self.eye[index]
        return features, self.labels[index]


def available_sessions(dataset_root: Path, subject: int, modality: Modality) -> list[int]:
    eeg_sessions = {
        int(path.stem.split("_")[1])
        for path in (dataset_root / "EEG").glob(f"{subject}_*.npz")
    }
    if modality == "eeg":
        sessions = eeg_sessions
    else:
        eye_sessions = {
            int(path.name.split("_")[1])
            for path in (dataset_root / "EYE").glob(f"{subject}_*")
        }
        sessions = eeg_sessions & eye_sessions
    return sorted(sessions)


def _load_recording(
    dataset_root: Path, subject: int, session: int, split_name: str, modality: Modality
) -> FeatureSplit:
    stem = f"{subject}_{session}"
    eeg_npz = np.load(dataset_root / "EEG" / f"{stem}.npz", allow_pickle=True)
    labels = np.asarray(eeg_npz[f"{split_name}_label"], dtype=np.int64)

    eeg = None
    if modality in ("eeg", "multimodal"):
        bands = pickle.loads(eeg_npz[f"{split_name}_data"])
        eeg = np.concatenate([bands[band] for band in BAND_ORDER], axis=1).astype(np.float32)
        if eeg.shape[1] != EEG_DIM:
            raise ValueError(f"{stem}: expected {EEG_DIM} EEG features, got {eeg.shape[1]}")

    eye = None
    if modality in ("eye", "multimodal"):
        eye_path = dataset_root / "EYE" / stem
        if not eye_path.exists():
            raise FileNotFoundError(f"Eye features are unavailable for recording {stem}.")
        with eye_path.open("rb") as file:
            eye_data = pickle.load(file)
        eye = np.asarray(eye_data[f"{split_name}_data_eye"], dtype=np.float32)
        if eye.shape != (len(labels), EYE_DIM):
            raise ValueError(f"{stem}: eye/label alignment failed: {eye.shape}, {labels.shape}")

    recordings = np.repeat(stem, len(labels))
    return FeatureSplit(eeg=eeg, eye=eye, labels=labels, recordings=recordings)


def _concatenate(parts: list[FeatureSplit]) -> FeatureSplit:
    if not parts:
        raise ValueError("Cannot concatenate an empty feature split.")
    return FeatureSplit(
        eeg=np.concatenate([part.eeg for part in parts]) if parts[0].eeg is not None else None,
        eye=np.concatenate([part.eye for part in parts]) if parts[0].eye is not None else None,
        labels=np.concatenate([part.labels for part in parts]),
        recordings=np.concatenate([part.recordings for part in parts]),
    )


def _scale(train: FeatureSplit, *others: FeatureSplit) -> None:
    for field in ("eeg", "eye"):
        train_array = getattr(train, field)
        if train_array is None:
            continue
        mean = train_array.mean(axis=0, keepdims=True)
        scale = train_array.std(axis=0, keepdims=True)
        scale[scale == 0] = 1.0
        setattr(train, field, ((train_array - mean) / scale).astype(np.float32))
        for split in others:
            array = getattr(split, field)
            assert array is not None
            setattr(split, field, ((array - mean) / scale).astype(np.float32))


def prepare_subject_dependent(
    dataset_root: Path,
    subject: int,
    modality: Modality,
    val_session: int = 3,
) -> PreparedData:
    """Prepare the course-standard within-subject protocol.

    Official first-nine-trial training data from one complete session is kept
    for validation, because individual trial boundaries cannot be reconstructed
    when adjacent trials share the same class label in the released features.
    The official last-six-trial split remains untouched for final testing.
    """
    sessions = available_sessions(dataset_root, subject, modality)
    if len(sessions) < 2:
        raise ValueError(f"Subject {subject} needs at least two available sessions, found {sessions}.")
    if val_session not in sessions:
        raise ValueError(f"Validation session {val_session} is not available; choose from {sessions}.")

    train_sessions = [session for session in sessions if session != val_session]
    train = _concatenate(
        [_load_recording(dataset_root, subject, session, "train", modality) for session in train_sessions]
    )
    valid = _load_recording(dataset_root, subject, val_session, "train", modality)
    test = _concatenate(
        [_load_recording(dataset_root, subject, session, "test", modality) for session in sessions]
    )
    _scale(train, valid, test)
    return PreparedData(
        train=train,
        valid=valid,
        test=test,
        sessions=sessions,
        subject=subject,
        val_session=val_session,
        modality=modality,
    )


def make_loaders(
    prepared: PreparedData,
    batch_size: int,
    seed: int,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(
            SeedDataset(prepared.train, prepared.modality),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            num_workers=num_workers,
        ),
        "valid": DataLoader(
            SeedDataset(prepared.valid, prepared.modality),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        "test": DataLoader(
            SeedDataset(prepared.test, prepared.modality),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
    }
