# Direction 2 Experiment Results

## Protocol

- Data: 12 subjects with paired EEG and eye features (`1-5`, `8-14`), three sessions per subject.
- Split: subject-dependent official split. The official last-six-trial portion is used only as test data; session 3 of the official training portion is used for validation and early stopping; sessions 1-2 are used for training.
- Preprocessing: EEG frequency-band features are concatenated into 310 dimensions, eye features retain 33 dimensions, and each modality is standardized using training data only.
- Training: seed `42`, up to `50` epochs, validation early stopping, GPU training on an NVIDIA RTX 3090.

## Comparison

| Model | Input | Test Accuracy (mean +/- std) | Test Macro-F1 (mean +/- std) |
| --- | --- | ---: | ---: |
| MLP | EEG | 0.7127 +/- 0.0817 | 0.6930 +/- 0.0928 |
| MLP | Eye movement | 0.6206 +/- 0.1254 | 0.5972 +/- 0.1240 |
| Early fusion MLP | EEG + eye movement | 0.7292 +/- 0.0668 | 0.7063 +/- 0.0889 |
| Gated fusion network | EEG + eye movement | **0.7382 +/- 0.0965** | **0.7127 +/- 0.1224** |

## Initial Finding

Both multimodal models outperform either eye movement alone or the EEG baseline on average. The gated two-branch fusion model provides the highest mean accuracy and macro-F1 in this run, improving mean accuracy over EEG-only MLP by 2.55 percentage points and over early fusion by 0.90 percentage points.

The experiment was run remotely from `/data/tanmingxuan/seed_direction2/direction2`; per-subject JSON results, a CSV table, checkpoints, and the full log remain in its uncommitted `outputs/full/` directory.
