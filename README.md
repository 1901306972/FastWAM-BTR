# FastWAM-BTR

Boundary triage and selective action smoothing for Fast-WAM.

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE)

## Overview

FastWAM-BTR is a lightweight post-processing module for action-chunk robot
policies. The Fast-WAM policy remains frozen. At each non-initial action-chunk
boundary, BTR uses five motion features to estimate whether the proposed
transition is harmful and whether it is intentional:

```text
[jump, jerk, dirconf, gtrans, ijerk]
```

The deployment gate is:

```text
gate = P(harmful) * (1 - P(intentional))
```

When the gate exceeds the selected threshold and no gripper transition is
detected, BTR applies a five-step soft correction to the pose dimensions. The
gripper dimension is always copied from the original action chunk.

This repository contains:

- the Fast-WAM runtime and BTR implementation;
- frozen LIBERO and RoboTwin boundary datasets;
- five-seed BTR training artifacts and selected checkpoints;
- paired Fast-WAM, naive smoothing, and BTR evaluation results;
- scripts for dataset construction, training, evaluation, and verification.

## Results

### LIBERO

Tasks 8-9 of all four LIBERO suites are held out from BTR training and
development selection. Each condition contains 160 paired episodes per method.

| Condition | Fast-WAM | Naive smoothing | BTR |
|---|---:|---:|---:|
| Clean | 150/160 | 149/160 | **155/160** |
| Stress | 131/160 | 134/160 | **140/160** |
| Combined | 281/320 | 283/320 | **295/320** |

For BTR versus Fast-WAM, the combined paired counts are 276 both successful,
5 Fast-WAM-only successes, 19 BTR-only successes, and 20 both failures. The
two-sided exact McNemar p-value is 0.00661.

Detailed suite and task results are available in
[BTR_TASK_HELDOUT_8_9_THREEWAY_REPORT.md](BTR_TASK_HELDOUT_8_9_THREEWAY_REPORT.md).

### RoboTwin

The RoboTwin evaluation uses three held-out tasks with randomized object
placement and 20 paired episodes per task.

| Task | Fast-WAM | BTR |
|---|---:|---:|
| `open_microwave` | 8/20 | **10/20** |
| `hanging_mug` | 9/20 | **10/20** |
| `turn_switch` | 13/20 | 13/20 |
| Combined | 30/60 | **33/60** |

See [ROBOTWIN_BTR_REPORT.md](ROBOTWIN_BTR_REPORT.md) for the paired breakdown.

## Installation

### Requirements

- Linux
- Python 3.10
- PyTorch 2.7.1
- CUDA-capable GPU for closed-loop Fast-WAM evaluation
- MuJoCo/EGL for LIBERO
- SAPIEN/Vulkan for RoboTwin

Create the Python environment:

```bash
conda create -n fastwam-btr python=3.10 -y
conda activate fastwam-btr

python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128
```

### Fast-WAM checkpoints

The official Fast-WAM checkpoints are not redistributed in this repository.
Download them from the
[Fast-WAM Hugging Face repository](https://huggingface.co/yuanty/fastwam):

```bash
python -m pip install -U huggingface_hub

huggingface-cli download yuanty/fastwam \
  libero_uncond_2cam224.pt \
  libero_uncond_2cam224_dataset_stats.json \
  robotwin_uncond_3cam_384.pt \
  robotwin_uncond_3cam_384_dataset_stats.json \
  --local-dir checkpoints/fastwam_release
```

### Simulation environments

LIBERO and RoboTwin are installed from their official repositories:

```bash
mkdir -p third_party

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install -e third_party/LIBERO

git clone https://github.com/RoboTwin-Platform/RoboTwin.git third_party/RoboTwin
git -C third_party/RoboTwin checkout bf44be51cf5717a5595ce59447f2cf5263d2aa95
patch -d third_party/RoboTwin -p1 < patches/robotwin_eval_policy.patch
```

Follow the official RoboTwin documentation to download its assets and install
system dependencies. Then set:

```bash
export PYTHONPATH="$PWD/src:$PWD/third_party/LIBERO:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

## Data Organization

### Dataset splits

| Domain | Split | Tasks | Episodes | Boundaries |
|---|---|---|---:|---:|
| LIBERO | Train | tasks 0-5 in each suite | 288 | 7,013 |
| LIBERO | Development | tasks 6-7 in each suite | 96 | 2,312 |
| LIBERO | Test | tasks 8-9 in each suite | 320 per method | - |
| RoboTwin | Train | 13 tasks | 160 | 2,506 |
| RoboTwin | Development | 4 tasks | 40 | 1,278 |
| RoboTwin | Test | 3 disjoint tasks | 60 per method | - |

The LIBERO train and development splits contain both clean and stress
conditions. Sampling is source/task and episode balanced so that long episodes
do not receive more weight simply because they contain more boundaries.

### Main artifact paths

| Content | Path |
|---|---|
| LIBERO train boundaries | `results/workshop_btr/libero_dataset/train_tasks_0_5.csv` |
| LIBERO development boundaries | `results/workshop_btr/libero_dataset/development_tasks_6_7.csv` |
| LIBERO training artifacts | `results/workshop_btr/libero_training/` |
| LIBERO paired BTR evaluation | `results/workshop_btr/libero_evaluation/` |
| LIBERO naive smoothing evaluation | `results/workshop_btr/libero_naive_evaluation/` |
| RoboTwin train/development data | `results/workshop_btr/robotwin_training/dataset/` |
| RoboTwin training artifacts | `results/workshop_btr/robotwin_training/training/` |
| RoboTwin held-out evaluation | `results/workshop_btr/robotwin_evaluation/` |

Training CSVs contain the five BTR features, harmful and intentional labels,
suite/task/trial identifiers, episode identifiers, condition metadata, and
boundary indices. Evaluation directories contain:

- `per_trial.csv`: one row per paired episode, including success and pairing
  metadata;
- `per_boundary.csv`: boundary features, BTR probabilities, gate values, and
  repair decisions;
- `provenance.json`: the frozen evaluation configuration and artifact
  references;
- `derived/`: paired summaries recomputed from the raw CSV files.

## Experiment Configuration

### BTR model

| Setting | Value |
|---|---|
| Input features | `jump, jerk, dirconf, gtrans, ijerk` |
| Network | `5 -> 128 -> 128 -> 128 -> 2` |
| Activation | SiLU |
| Dropout | 0.1 |
| Outputs | Independent harmful and intentional logits |
| Blend length | 5 action steps |
| Gripper safety threshold | 0.3 |
| Deployment gate threshold | 0.55 |
| LIBERO selected seed | 37 |
| RoboTwin selected seed | 23 |

The final correction is:

```text
corrected = raw + gate * (blend - raw)
```

Feature normalization statistics are fitted on the training split and stored
inside each BTR checkpoint.

### Training

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Batch size | 256 |
| Maximum epochs | 200 |
| Training seeds | 11, 23, 37, 53, 71 |
| LIBERO checkpoint selection | Development macro-source gate AUC |
| LIBERO threshold selection | Development macro-source F1 |
| RoboTwin checkpoint selection | Development macro-task gate AUC |
| RoboTwin threshold selection | Development balanced accuracy |

### Closed-loop evaluation

| Domain | Condition | Replan | Observation jitter | Trials per task |
|---|---|---:|---:|---:|
| LIBERO | Clean | 10 | 0 | 20 |
| LIBERO | Stress | 5 | 8 | 20 |
| RoboTwin | Randomized placement | 24 | 0 | 20 |

Fast-WAM and BTR use paired environment seeds and matching initial-state
receipts. One checkpoint and one threshold are used across all test tasks
within each domain.

## Reproduction

### Verify released datasets and results

The verifier runs on CPU and does not launch simulation or training:

```bash
python tools/verify_release.py
```

It recounts the datasets, reloads the selected checkpoints, recomputes paired
success statistics, and validates the released artifact references.

### Build the LIBERO boundary dataset

```bash
python experiments/libero/btr/build_task_heldout_dataset.py \
  --manifest experiments/libero/btr/manifests/dataset_manifest.json \
  --output-root scratch/libero_dataset
```

### Train BTR on LIBERO

Copy the training manifest to a scratch location and change its output root to
an empty directory. Then run:

```bash
for seed in 11 23 37 53 71; do
  python experiments/libero/btr/run_task_heldout_training.py \
    --manifest scratch/training_manifest.json \
    --seed "$seed" \
    --device cuda:0
done

python experiments/libero/btr/run_task_heldout_training.py \
  --manifest scratch/training_manifest.json \
  --finalize-only
```

### Evaluate on LIBERO

```bash
python experiments/libero/btr/evaluate_task_heldout_btr.py prepare \
  --output-root scratch/libero_evaluation

python experiments/libero/btr/evaluate_task_heldout_btr.py run \
  --manifest scratch/libero_evaluation/protocol_manifest.json \
  --condition clean \
  --suite libero_spatial \
  --gpu 0

python experiments/libero/btr/evaluate_task_heldout_btr.py status \
  --manifest scratch/libero_evaluation/protocol_manifest.json
```

Run all four suites under both conditions, then use the `finalize` command to
produce the paired summary.

### RoboTwin entry points

| Stage | Entry point |
|---|---|
| Boundary collection | `experiments/robotwin/btr_domain/collect_baseline_boundaries.py` |
| Dataset construction | `experiments/robotwin/btr_domain/build_dataset.py` |
| Training | `experiments/robotwin/btr_domain/train_btr.py` |
| Development selection | `experiments/robotwin/btr_domain/select_deployment.py` |
| Held-out evaluation | `experiments/robotwin/btr_domain/run_heldout_btr.py` |
| Paired analysis | `experiments/robotwin/btr_domain/analyze_heldout.py` |

The frozen settings are stored in `training_protocol.json` and
`evaluation_protocol.json` in the same directory. Use copied protocols with
new output paths for fresh runs; released results are never overwritten.

## Repository Structure

```text
FastWAM-BTR/
|-- checkpoints/          Fast-WAM normalization statistics
|-- configs/              Fast-WAM and simulator configuration
|-- data/                 Prompt embeddings and dataset statistics
|-- experiments/
|   |-- libero/           LIBERO data, training, and evaluation scripts
|   `-- robotwin/         RoboTwin data, training, and evaluation scripts
|-- results/workshop_btr/
|   |-- libero_dataset/
|   |-- libero_training/
|   |-- libero_evaluation/
|   |-- libero_naive_evaluation/
|   |-- robotwin_training/
|   `-- robotwin_evaluation/
|-- src/fastwam/          Fast-WAM runtime and BTR implementation
|-- tests/                Runtime and adapter tests
|-- tools/                Release verification
`-- patches/              RoboTwin evaluation integration
```

Additional protocol details are available in
[EXPERIMENT_SETUP.md](EXPERIMENT_SETUP.md).

## Citation

FastWAM-BTR builds on Fast-WAM. Please cite the Fast-WAM paper and the LIBERO
or RoboTwin benchmark used in your experiments:

```bibtex
@article{yuan2026fastwam,
  title   = {Fast-WAM: Do World Action Models Need Test-time Future Imagination?},
  author  = {Tianyuan Yuan and Zibin Dong and Yicheng Liu and Hang Zhao},
  journal = {arXiv preprint arXiv:2603.16666},
  year    = {2026},
  url     = {https://arxiv.org/abs/2603.16666}
}
```

## Acknowledgements

This project uses
[Fast-WAM](https://github.com/yuantianyuan01/FastWAM),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin), and
[Wan2.2](https://github.com/Wan-Video/Wan2.2).

## License

Project-authored code is released under the [MIT License](LICENSE). Upstream
dependencies remain under their respective licenses.
