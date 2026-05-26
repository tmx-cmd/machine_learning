"""Run the four comparable direction-2 model/input configurations."""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EEG, eye and multimodal ablations.")
    parser.add_argument("--subject", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    experiments = [
        ("eeg", "early"),
        ("eye", "early"),
        ("multimodal", "early"),
        ("multimodal", "gated"),
    ]
    for modality, fusion in experiments:
        command = [
            sys.executable,
            "-m",
            "seed_multimodal.train",
            "--subject",
            str(args.subject),
            "--epochs",
            str(args.epochs),
            "--device",
            args.device,
            "--modality",
            modality,
            "--fusion",
            fusion,
        ]
        print(f"\nRunning modality={modality}, fusion={fusion}")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
