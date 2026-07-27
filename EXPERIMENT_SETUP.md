# Experiment Setup

## Dataset

We construct a task-disjoint BTR dataset from frozen Fast-WAM baseline rollouts
over the four LIBERO suites: Spatial, Object, Goal, and LIBERO-10. Tasks 0-5 in
each suite are used for training, tasks 6-7 for Development, and tasks 8-9 only
for held-out evaluation. For training and Development, six fixed trial IDs
(`0-5`) are selected for every suite-task-condition cell. The clean condition
uses `replan=10` and observation jitter 0; the stress condition uses `replan=5`
and observation jitter 8.

| Split | Tasks per suite | Episodes | Boundaries | Harmful | Intentional | Benign |
|---|---|---:|---:|---:|---:|---:|
| Train | 0-5 | 288 | 7,013 | 792 | 1,064 | 5,157 |
| Development | 6-7 | 96 | 2,312 | 363 | 319 | 1,630 |
| Test | 8-9 | 160 per condition and method | Not used | Not used | Not used | Not used |

The labels are weak outcome-derived labels, not manually verified causal
boundary ground truth. Every boundary in a failed Fast-WAM episode is initially
labeled harmful, and every intentional label is initialized to zero. The fixed
v3d geometric repair rules are then applied once. This dataset uses the v3d
labeling policy but is not an official released v3d dataset.

Training uses source-episode-balanced sampling. A source is selected uniformly,
then an episode within that source, and finally a boundary within that episode.
Thus long failed episodes do not receive more total probability merely because
they contain more boundaries. Under this effective sampler, harmful and
intentional positive rates are 2.92% and 13.15%, yielding BCE positive weights
of 33.25 and 6.61. Feature normalization statistics and class weights are fitted
on training data under the same effective distribution and stored in the
checkpoint.

## Model and optimization

BTR-Net receives five boundary features in the order `[jump, jerk, dirconf,
gtrans, ijerk]`. It is a `5-128-128-128-2` MLP with SiLU activations and dropout
0.1. The two logits independently model harmful and intentional probabilities
and are optimized using weighted binary cross-entropy. We use AdamW with a
learning rate of `1e-3`, weight decay `1e-4`, batch size 256, cosine learning-rate
decay, and a maximum of 200 epochs.

Five initialization seeds `{11, 23, 37, 53, 71}` are trained. At every epoch,
the checkpoint is evaluated on Development. The best epoch for each seed is
selected by macro-average gate AUC over the clean and stress sources. A single
global gate threshold is then selected on Development by maximizing macro-source
F1 over `0.05-0.90` with step 0.01. Seed 37 at logged epoch index 150 is selected,
with a global deployment threshold of 0.55. No task 8-9 outcome is used in this
selection.

## Deployment

The gate is

```text
g = P(harmful) * (1 - P(intentional)).
```

When `g > 0.55` and `gtrans <= 0.3`, BTR constructs a five-step linear blend
toward the last action actually executed by the preceding chunk. The gripper
dimension is unchanged. The final action is a soft correction:

```text
corrected = raw + g * (blend - raw).
```

The same checkpoint, threshold, blend length, and safety rule are used for all
four suites and both evaluation conditions. No task-specific cap or auxiliary
model is used.

## Held-out evaluation

Tasks 8-9 of each suite are evaluated with 20 paired episode seeds per task.
This gives 160 paired episodes per method under clean and another 160 under
stress. Fast-WAM and BTR use identical episode seeds, environment seeds, initial
state hashes, initial observation hashes, and plan-0 raw action chunks. Success
flips are analyzed with the two-sided exact McNemar test.

| Condition | Fast-WAM | BTR | Rescued | Destroyed | Exact p |
|---|---:|---:|---:|---:|---:|
| Clean | 150/160 | 155/160 | 6 | 1 | 0.125000 |
| Stress | 131/160 | 140/160 | 13 | 4 | 0.049042 |
| Combined | 281/320 | 295/320 | 19 | 5 | 0.006611 |

Tasks 8-9 are strictly absent from model fitting and Development selection, but
their outcomes had been observed in earlier local work. The correct claim is a
strict model-level task holdout, not a historically untouched benchmark.
