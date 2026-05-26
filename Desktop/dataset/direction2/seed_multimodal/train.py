"""Command-line training entry point for direction 2 SEED experiments."""

from __future__ import annotations

import argparse
import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import make_loaders, prepare_subject_dependent
from .models import build_model


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Train SEED direction-2 single/multimodal models.")
    parser.add_argument("--dataset-root", type=Path, default=project_root / "dataset")
    parser.add_argument("--output-dir", type=Path, default=project_root / "direction2" / "outputs")
    parser.add_argument("--subject", type=int, default=1, help="Subject ID for subject-dependent evaluation.")
    parser.add_argument("--val-session", type=int, default=3, help="Complete session reserved for validation.")
    parser.add_argument("--modality", choices=["eeg", "eye", "multimodal"], default="multimodal")
    parser.add_argument("--fusion", choices=["early", "gated"], default="gated")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return torch.device(requested)


def classification_metrics(true: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    confusion = np.zeros((3, 3), dtype=np.int64)
    for target, prediction in zip(true, predicted):
        confusion[target, prediction] += 1
    report: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []
    for label in range(3):
        true_positive = int(confusion[label, label])
        predicted_total = int(confusion[:, label].sum())
        true_total = int(confusion[label, :].sum())
        precision = true_positive / predicted_total if predicted_total else 0.0
        recall = true_positive / true_total if true_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[str(label)] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": true_total,
        }
        f1_scores.append(f1)
    return {
        "accuracy": float((true == predicted).mean()),
        "macro_f1": float(np.mean(f1_scores)),
        "confusion_matrix": confusion.tolist(),
        "classification_report": report,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module, loader: torch.utils.data.DataLoader, device: torch.device
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for features, labels in loader:
        features = {name: values.to(device) for name, values in features.items()}
        logits = model(features)
        predictions.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(labels.numpy())
    true = np.concatenate(targets)
    predicted = np.concatenate(predictions)
    return classification_metrics(true, predicted), true, predicted


def train(args: argparse.Namespace) -> dict[str, object]:
    seed_everything(args.seed)
    device = select_device(args.device)
    prepared = prepare_subject_dependent(
        dataset_root=args.dataset_root,
        subject=args.subject,
        modality=args.modality,
        val_session=args.val_session,
    )
    loaders = make_loaders(prepared, args.batch_size, args.seed)
    model = build_model(args.modality, args.fusion, args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    criterion = nn.CrossEntropyLoss()

    best_state = deepcopy(model.state_dict())
    best_valid_accuracy = -1.0
    remaining_patience = args.patience
    history: list[dict[str, float | int]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for features, labels in loaders["train"]:
            features = {name: values.to(device) for name, values in features.items()}
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.shape[0]

        valid_metrics, _, _ = evaluate(model, loaders["valid"], device)
        valid_accuracy = float(valid_metrics["accuracy"])
        valid_macro_f1 = float(valid_metrics["macro_f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / len(prepared.train),
                "valid_accuracy": valid_accuracy,
                "valid_macro_f1": valid_macro_f1,
            }
        )
        print(
            f"epoch={epoch:03d} loss={history[-1]['train_loss']:.4f} "
            f"val_acc={valid_accuracy:.4f} val_f1={valid_macro_f1:.4f}"
        )
        if valid_accuracy > best_valid_accuracy:
            best_valid_accuracy = valid_accuracy
            best_state = deepcopy(model.state_dict())
            remaining_patience = args.patience
        else:
            remaining_patience -= 1
            if remaining_patience == 0:
                print(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    test_metrics, _, _ = evaluate(model, loaders["test"], device)
    test_accuracy = float(test_metrics["accuracy"])
    test_macro_f1 = float(test_metrics["macro_f1"])
    experiment_name = (
        f"subject{args.subject}_{args.modality}_"
        f"{args.fusion if args.modality == 'multimodal' else 'mlp'}_seed{args.seed}"
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / f"{experiment_name}.pt"
    result_path = args.output_dir / f"{experiment_name}.json"
    torch.save(model.state_dict(), checkpoint_path)
    results: dict[str, object] = {
        "experiment": experiment_name,
        "protocol": "subject-dependent official test; validation holds out one complete train session",
        "subject": args.subject,
        "sessions": prepared.sessions,
        "validation_session": args.val_session,
        "modality": args.modality,
        "fusion": args.fusion if args.modality == "multimodal" else "mlp",
        "device": str(device),
        "sample_counts": {
            "train": len(prepared.train),
            "valid": len(prepared.valid),
            "test": len(prepared.test),
        },
        "best_valid_accuracy": best_valid_accuracy,
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "confusion_matrix": test_metrics["confusion_matrix"],
        "classification_report": test_metrics["classification_report"],
        "history": history,
    }
    result_path.write_text(json.dumps(results, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"test_acc={test_accuracy:.4f} test_f1={test_macro_f1:.4f}")
    print(f"saved results to {result_path}")
    return results


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
