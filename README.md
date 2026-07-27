# FastWAM-BTR

<div align="center">

**Lightweight boundary triage and repair for action-chunk robot policies**

Geometry-only | Task-held-out model selection | Strictly paired closed-loop evaluation

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Fast--WAM](https://img.shields.io/badge/Base_policy-Fast--WAM-246BCE)](https://arxiv.org/abs/2603.16666)
[![License](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE)
[![Artifact](https://img.shields.io/badge/Results-reproducible-2EA44F)](RELEASE_MANIFEST.json)

[Results](#results) | [Method](#method) | [Data](#data-and-model-selection) | [Quick start](#quick-start) | [Reproduction](#reproduction) | [Limitations](#scope-and-limitations)

</div>

## Overview

FastWAM-BTR adds a **34,050-parameter post-processing network** to a frozen
[Fast-WAM](https://yuantianyuan01.github.io/FastWAM/) policy. It detects risky
discontinuities between consecutive action chunks and selectively applies a
short, soft correction. Fast-WAM itself is not fine-tuned.

At every non-initial chunk boundary, BTR compares the first two proposed
actions with the **last action actually executed** from the preceding chunk.
Five geometry features are passed to a small MLP, which independently predicts
whether the boundary is harmful and whether the discontinuity is intentional.
Only high-confidence, non-gripper transitions are repaired.

> [!IMPORTANT]
> This release is the **geometry-only BTR** study. It does not contain a
> semantic head, counterfactual model, task-specific repair cap, or zero-shot
> cross-domain claim. LIBERO and RoboTwin use separately trained BTR
> checkpoints; Development selection happens to choose the same threshold,
> `0.55`, in both domains.
>
> The two 12 GB Fast-WAM base checkpoints are official upstream releases and
> are intentionally not redistributed in this repository. The setup commands
> below download them from the official Fast-WAM Hugging Face page.

The repository includes frozen training CSVs, all five-seed BTR artifacts,
selected checkpoints, raw paired evaluation rows, unconditional smoothing
controls, exact provenance receipts, and a CPU-only verifier.

## Results

### LIBERO: tasks 8-9 held out from fitting and selection

Each condition covers all four suites, tasks 8-9, and 20 paired trials per
task: `4 suites x 2 tasks x 20 trials = 160 episodes` per method.

| Condition | Fast-WAM | Naive blend | BTR | BTR vs. Fast-WAM |
|---|---:|---:|---:|---:|
| Clean (`replan=10`, OJ=0) | 150/160 (93.8%) | 149/160 (93.1%) | **155/160 (96.9%)** | **+5** |
| Stress (`replan=5`, OJ=8) | 131/160 (81.9%) | 134/160 (83.8%) | **140/160 (87.5%)** | **+9** |
| Combined | 281/320 (87.8%) | 283/320 (88.4%) | **295/320 (92.2%)** | **+14** |

For BTR versus Fast-WAM, the combined paired cells are
`success-success / success-failure / failure-success / failure-failure =
276 / 5 / 19 / 20`. The exact two-sided McNemar p-value is **0.00661**.

The unconditional five-step blend changes the combined result by only `+2`,
while selective BTR changes it by `+14`. Full suite/task tables and all three
pairwise comparisons are in
[BTR_TASK_HELDOUT_8_9_THREEWAY_REPORT.md](BTR_TASK_HELDOUT_8_9_THREEWAY_REPORT.md).

### RoboTwin: randomized task-held-out evaluation

All three tasks use `demo_randomized`, `replan=24`, and 20 strictly paired
episodes.

| Task | Fast-WAM | BTR | Change |
|---|---:|---:|---:|
| `open_microwave` | 8/20 | **10/20** | +2 |
| `hanging_mug` | 9/20 | **10/20** | +1 |
| `turn_switch` | 13/20 | 13/20 | 0 |
| Combined | 30/60 (50.0%) | **33/60 (55.0%)** | +3 |

The paired cells are `25 / 5 / 8 / 22`, with exact McNemar `p=0.58105`.
This is a positive point estimate, not a statistically significant result at
the current sample size. See
[ROBOTWIN_BTR_DOMAIN_V2_REPORT.md](ROBOTWIN_BTR_DOMAIN_V2_REPORT.md).

## Method

```mermaid
flowchart LR
    P["Last action actually executed"] --> F["Five boundary features"]
    R["Fast-WAM raw action chunk"] --> F
    F --> N["BTR-Net<br/>5-128-128-128-2"]
    N --> H["P(harmful)"]
    N --> I["P(intentional)"]
    H --> G["g = P(harmful) x (1 - P(intentional))"]
    I --> G
    G --> D{"g > 0.55 and<br/>gtrans <= 0.3?"}
    D -->|No| K["Keep raw chunk"]
    D -->|Yes| B["Five-step pose blend"]
    R --> B
    P --> B
    B --> C["Soft corrected chunk"]
```

### Boundary features

Let `a_prev` be the last action actually sent by the previous chunk and
`a0, a1` the first two actions of the new raw chunk.

| Feature | Definition | Interpretation |
|---|---|---|
| `jump` | `||a0 - a_prev||` | Boundary discontinuity magnitude |
| `jerk` | `||a1 - 2 a0 + a_prev||` | Second-order change across the boundary |
| `dirconf` | `1 - cos(a0-a_prev, a1-a0)` | Direction conflict |
| `gtrans` | `|gripper(a0) - gripper(a_prev)|` | Gripper-state transition |
| `ijerk` | `||a1 - a0||` | Immediate within-chunk change |

The feature order is fixed as:

```text
[jump, jerk, dirconf, gtrans, ijerk]
```

### Triage and repair

The network is a `5 -> 128 -> 128 -> 128 -> 2` MLP with SiLU activations and
dropout `0.1`. Its two logits use independent sigmoids:

```text
gate = P(harmful) * (1 - P(intentional))
```

When `gate > 0.55` and `gtrans <= 0.3`, the first five pose actions are blended
toward `a_prev`. The gripper coordinate is restored exactly. The final repair
is soft rather than a hard replacement:

```text
corrected = raw + gate * (blend - raw)
```

Feature mean and standard deviation are fitted on the training split and saved
inside each checkpoint. The released experiments explicitly pass threshold
`0.55`; the generic `0.3` default in the low-level API is not the frozen
experimental setting.

## Data and model selection

| Domain | Split | Tasks | Episodes | Boundaries | Harmful | Intentional |
|---|---|---|---:|---:|---:|---:|
| LIBERO | Train | tasks 0-5 in each suite | 288 | 7,013 | 792 | 1,064 |
| LIBERO | Development | tasks 6-7 in each suite | 96 | 2,312 | 363 | 319 |
| LIBERO | Test | tasks 8-9 in each suite | 320 per method | - | - | - |
| RoboTwin | Train | 13 tasks | 160 | 2,506 | 693 | 16 |
| RoboTwin | Development | 4 tasks | 40 | 1,278 | 560 | 20 |
| RoboTwin | Test | 3 disjoint tasks | 60 per method | - | - | - |

The labels are weak, outcome-derived labels rather than manually verified
causal boundary annotations. A boundary from a failed baseline episode starts
as harmful, after which the fixed v3d geometric relabeling rules are applied
once.

Training uses source/task and episode-balanced sampling so that long failed
episodes do not dominate merely by containing more boundaries. Five
initialization seeds are trained: `{11, 23, 37, 53, 71}`.

| Domain | Checkpoint selection | Threshold selection | Selected seed | Threshold |
|---|---|---|---:|---:|
| LIBERO | Development macro-source gate AUC | Development macro-source F1 | 37 | 0.55 |
| RoboTwin | Development macro-task gate AUC | Development balanced accuracy | 23 | 0.55 |

No held-out task outcome is used to fit a network, select a checkpoint, or
select a threshold.

## Quick start

### Requirements

- Linux and Python 3.10
- PyTorch 2.7.1 with CUDA 12.8 for closed-loop policy evaluation
- NVIDIA GPU for Fast-WAM rollout; BTR-only checks run on CPU
- EGL/MuJoCo for LIBERO and Vulkan/SAPIEN for RoboTwin
- `ffmpeg` for optional rollout videos

The Python dependency versions are pinned in [pyproject.toml](pyproject.toml).
A typical environment is:

```bash
conda create -n fastwam-btr python=3.10 -y
conda activate fastwam-btr
python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . --extra-index-url https://download.pytorch.org/whl/cu128
```

### Download the official Fast-WAM checkpoints

The base policies are downloaded unchanged from the
[official Fast-WAM release](https://huggingface.co/yuanty/fastwam):

```bash
python -m pip install -U huggingface_hub
huggingface-cli download yuanty/fastwam \
  libero_uncond_2cam224.pt \
  libero_uncond_2cam224_dataset_stats.json \
  robotwin_uncond_3cam_384.pt \
  robotwin_uncond_3cam_384_dataset_stats.json \
  --local-dir checkpoints/fastwam_release
```

The expected SHA-256 values and byte sizes are recorded in
[RELEASE_MANIFEST.json](RELEASE_MANIFEST.json). Fast-WAM resolves the official
Wan2.2 components through its model loader; for an offline setup, place
`Wan2.2_VAE.safetensors` under
`checkpoints/DiffSynth-Studio/Wan-Series-Converted-Safetensors/`.

### Install the upstream simulators

LIBERO and RoboTwin are maintained in their own repositories and are not
duplicated here. Clone the pinned versions into `third_party/`:

```bash
mkdir -p third_party

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git third_party/LIBERO
git -C third_party/LIBERO checkout 8f1084e3132a39270c3a13ebe37270a43ece2a01
python -m pip install -e third_party/LIBERO

git clone https://github.com/RoboTwin-Platform/RoboTwin.git third_party/RoboTwin
git -C third_party/RoboTwin checkout bf44be51cf5717a5595ce59447f2cf5263d2aa95
patch -d third_party/RoboTwin -p1 < patches/robotwin_eval_policy.patch
```

The RoboTwin patch adds strict paired seeds, raw per-trial/per-boundary output,
observation-jitter receipts, and the BTR runtime hook. Download RoboTwin assets
and install its system dependencies using the
[official instructions](https://robotwin-platform.github.io/doc/usage/robotwin-install.html).

Set the local import paths from the project root:

```bash
export PYTHONPATH="$PWD/src:$PWD/third_party/LIBERO:$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

### Verify the release on CPU

```bash
python tools/verify_release.py
```

This independently recounts the frozen datasets and raw paired results,
recomputes exact McNemar statistics, checks BTR checkpoint invariants,
recomputes RoboTwin Development selection, validates provenance receipts, and
checks the recorded artifact hashes. Missing official external model/simulator
artifacts are reported as external rather than treated as repository damage.
It does not launch training or simulation.

After downloading the official Fast-WAM checkpoints, their recorded hashes can
also be checked:

```bash
python tools/verify_release.py --full-hash
```

### Use the BTR correction operator

```python
from pathlib import Path

import numpy as np

from fastwam.btr_deployment import correct_chunk_np
from fastwam.btr_net import load_btr_net

checkpoint = Path(
    "results/workshop_btr/task_heldout_training_v1/"
    "coherent_source_episode/seed_37/btr_v3d.pt"
)
net = load_btr_net(checkpoint, map_location="cpu")

# raw: denormalized executable actions with shape [T, 7]
# prev: last action actually executed, with shape [7]
raw = np.asarray(..., dtype=np.float32)
prev = np.asarray(..., dtype=np.float32)

corrected, receipt = correct_chunk_np(
    net,
    raw,
    prev,
    gate_thresh=0.55,
    gripper_safety_thresh=0.3,
)

print(receipt.gate, receipt.repaired, receipt.preserved_by_gripper_safety)
```

## Reproduction

> [!CAUTION]
> The committed `results/` tree is immutable evidence. Builders and trainers
> fail closed instead of overwriting existing artifacts. Use a scratch output
> directory and a copied manifest/protocol for new runs.

### Rebuild the LIBERO task-held-out CSVs

```bash
python experiments/libero/btr_v3d/build_task_heldout_dataset_v1.py \
  --output-root scratch/libero_dataset
```

### Reproduce five-seed LIBERO BTR training

Copy
`experiments/libero/btr_v3d/manifests/workshop_btr_task_heldout_training_v1.json`
to a project-local scratch manifest and change `outputs.root` to an empty
scratch directory. Then run:

```bash
for seed in 11 23 37 53 71; do
  python experiments/libero/btr_v3d/run_task_heldout_training_v1.py \
    --manifest scratch/libero_training_manifest.json \
    --seed "$seed" \
    --device cuda:0
done

python experiments/libero/btr_v3d/run_task_heldout_training_v1.py \
  --manifest scratch/libero_training_manifest.json \
  --finalize-only
```

### Reproduce LIBERO paired evaluation

Prepare a fresh protocol, run one shard per condition and suite, then finalize:

```bash
python experiments/libero/btr_v3d/evaluate_task_heldout_btr_v1.py prepare \
  --output-root scratch/libero_evaluation

python experiments/libero/btr_v3d/evaluate_task_heldout_btr_v1.py run \
  --manifest scratch/libero_evaluation/protocol_manifest.json \
  --condition clean \
  --suite libero_spatial \
  --gpu 0

python experiments/libero/btr_v3d/evaluate_task_heldout_btr_v1.py status \
  --manifest scratch/libero_evaluation/protocol_manifest.json

python experiments/libero/btr_v3d/evaluate_task_heldout_btr_v1.py finalize \
  --manifest scratch/libero_evaluation/protocol_manifest.json
```

Repeat `run` for `clean` and `stress` across `libero_spatial`,
`libero_object`, `libero_goal`, and `libero_10`.

### RoboTwin entry points

```text
Dataset assembly     experiments/robotwin/btr_domain/build_dataset_v1.py
Five-seed training   experiments/robotwin/btr_domain/train_robotwin_btr_v1.py
Final selection      experiments/robotwin/btr_domain/select_robotwin_deployment_v2.py
Held-out evaluation  experiments/robotwin/btr_domain/run_heldout_btr_v1.py
Paired analysis      experiments/robotwin/btr_domain/analyze_heldout_v1.py
```

The full frozen settings are in
[experiments/robotwin/btr_domain/protocol_v1.json](experiments/robotwin/btr_domain/protocol_v1.json)
and
[experiments/robotwin/btr_domain/protocol_v2.json](experiments/robotwin/btr_domain/protocol_v2.json).

## Released artifacts

| Artifact | Path | Size |
|---|---|---:|
| LIBERO BTR checkpoint | `results/workshop_btr/task_heldout_training_v1/coherent_source_episode/seed_37/btr_v3d.pt` | 189,125 B |
| RoboTwin BTR checkpoint | `results/workshop_btr/robotwin_domain_v1/training/task_episode_balanced/seed_23/btr_robotwin.pt` | 172,309 B |
| Official LIBERO Fast-WAM checkpoint (external) | `checkpoints/fastwam_release/libero_uncond_2cam224.pt` | 12.04 GB |
| Official RoboTwin Fast-WAM checkpoint (external) | `checkpoints/fastwam_release/robotwin_uncond_3cam_384.pt` | 12.04 GB |
| Official Wan2.2 VAE (external) | `checkpoints/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors` | 74.45 MB |

All canonical paths, sizes, checksums, selected seeds, thresholds, and headline
results are machine-readable in [RELEASE_MANIFEST.json](RELEASE_MANIFEST.json).

## Repository layout

```text
FastWAM-BTR/
|-- checkpoints/              Included normalization statistics; models external
|-- configs/                  Fast-WAM data, model, task, and simulator configs
|-- data/                     RoboTwin statistics and LIBERO prompt embeddings
|-- experiments/
|   |-- libero/               Dataset, training, paired evaluation, naive control
|   `-- robotwin/             Data collection, BTR training, deployment, analysis
|-- results/workshop_btr/
|   |-- task_heldout_*        Canonical LIBERO data, models, and evaluations
|   |-- libero_baseline_*     Frozen Fast-WAM controls
|   `-- robotwin_domain_*     RoboTwin collection, training, and evaluation
|-- src/fastwam/              Fast-WAM runtime and BTR implementation
|-- tests/                    RoboTwin adapter and runtime invariants
|-- patches/                  Minimal RoboTwin paired-evaluation integration
|-- third_party/              Local simulator clones created during setup
|-- tools/verify_release.py   CPU-only artifact verifier
`-- RELEASE_MANIFEST.json     Canonical machine-readable release inventory
```

For a file-by-file experimental description, see
[EXPERIMENT_SETUP.md](EXPERIMENT_SETUP.md). For paired LIBERO details, see
[BTR_TASK_HELDOUT_8_9_EVALUATION_REPORT.md](BTR_TASK_HELDOUT_8_9_EVALUATION_REPORT.md).

## Scope and limitations

- BTR labels are weak outcome-derived labels, not manually verified causal
  annotations for every boundary.
- LIBERO tasks 8-9 are absent from model fitting and Development selection,
  but their outcomes had been observed in earlier local work. The supported
  claim is **strict model-level task holdout**, not a historically untouched
  benchmark.
- RoboTwin improves from 30/60 to 33/60, but the paired result is not
  statistically significant at the current sample size.
- The LIBERO and RoboTwin BTR checkpoints are trained within their respective
  domains. This release does not claim that one BTR checkpoint transfers
  unchanged across action spaces.
- Closed-loop outcomes can be sensitive to simulator, renderer, driver, and
  numerical differences. Pairing receipts bind seeds, initial states,
  observations, and plan-0 action chunks wherever the runtime exposes them.
- The release studies geometry-only selective smoothing. Semantic and
  counterfactual variants are outside its scope.

## Citation

FastWAM-BTR builds on **Fast-WAM: Do World Action Models Need Test-time Future
Imagination?** If this code is useful, cite the Fast-WAM paper and the relevant
LIBERO/RoboTwin benchmarks:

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

This project uses [Fast-WAM](https://github.com/yuantianyuan01/FastWAM),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin), and
[Wan2.2](https://github.com/Wan-Video/Wan2.2). These upstream projects are
installed separately and remain under their respective licenses.

## License

Project-authored code is released under the [MIT License](LICENSE). Upstream
dependencies remain under their respective licenses.
