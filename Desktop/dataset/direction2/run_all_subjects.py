"""Run and summarize direction-2 comparisons for every paired-data subject."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path


EXPERIMENTS = [
    ("eeg", "early", "EEG MLP"),
    ("eye", "early", "Eye MLP"),
    ("multimodal", "early", "Early fusion"),
    ("multimodal", "gated", "Gated fusion"),
]


def paired_subjects(dataset_root: Path) -> list[int]:
    eeg_subjects = {int(path.stem.split("_")[0]) for path in (dataset_root / "EEG").glob("*_1.npz")}
    eye_subjects = {int(path.name.split("_")[0]) for path in (dataset_root / "EYE").glob("*_1")}
    return sorted(eeg_subjects & eye_subjects)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Run all paired-subject direction-2 experiments.")
    parser.add_argument("--dataset-root", type=Path, default=project_root / "dataset")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--subjects", type=int, nargs="*", help="Subset of subject IDs; default discovers all.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--val-session", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    subjects = args.subjects or paired_subjects(args.dataset_root)
    if not subjects:
        raise ValueError("No subjects with paired EEG and eye data were found.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, object]] = []
    for subject in subjects:
        for modality, fusion, model_name in EXPERIMENTS:
            command = [
                sys.executable,
                "-m",
                "seed_multimodal.train",
                "--dataset-root",
                str(args.dataset_root),
                "--output-dir",
                str(args.output_dir),
                "--subject",
                str(subject),
                "--val-session",
                str(args.val_session),
                "--epochs",
                str(args.epochs),
                "--device",
                args.device,
                "--modality",
                modality,
                "--fusion",
                fusion,
            ]
            print(f"\nRunning subject={subject}, model={model_name}", flush=True)
            subprocess.run(command, check=True)
            suffix = fusion if modality == "multimodal" else "mlp"
            result_file = args.output_dir / f"subject{subject}_{modality}_{suffix}_seed42.json"
            results = json.loads(result_file.read_text(encoding="utf-8"))
            rows.append(
                {
                    "subject": subject,
                    "model": model_name,
                    "modality": modality,
                    "fusion": suffix,
                    "test_accuracy": results["test_accuracy"],
                    "test_macro_f1": results["test_macro_f1"],
                }
            )

    detailed_path = args.output_dir / "all_subject_results.csv"
    with detailed_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for _, _, model_name in EXPERIMENTS:
        model_rows = [row for row in rows if row["model"] == model_name]
        accuracies = [float(row["test_accuracy"]) for row in model_rows]
        f1_scores = [float(row["test_macro_f1"]) for row in model_rows]
        summary.append(
            {
                "model": model_name,
                "subjects": len(model_rows),
                "accuracy_mean": statistics.mean(accuracies),
                "accuracy_std": statistics.pstdev(accuracies),
                "macro_f1_mean": statistics.mean(f1_scores),
                "macro_f1_std": statistics.pstdev(f1_scores),
            }
        )
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary (mean +/- std)")
    for result in summary:
        print(
            f"{result['model']:<13} acc={result['accuracy_mean']:.4f} +/- "
            f"{result['accuracy_std']:.4f} f1={result['macro_f1_mean']:.4f} +/- "
            f"{result['macro_f1_std']:.4f}"
        )
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
