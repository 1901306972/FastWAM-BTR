# Strict Task-Held-Out BTR Evaluation: LIBERO Tasks 8-9

Train uses tasks 0-5, Development uses tasks 6-7, and evaluation uses tasks 8-9.
The Fast-WAM control is reused from the exact same task/trial/seed cohort.

| Condition | Fast-WAM | Task-held-out BTR | Rescued | Destroyed | Net | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| clean | 150/160 (93.8%) | 155/160 (96.9%) | 6 | 1 | +5 | 0.125 |
| stress | 131/160 (81.9%) | 140/160 (87.5%) | 13 | 4 | +9 | 0.0490417 |

## Per Suite

### Clean

| Suite | Fast-WAM | Task-held-out BTR |
|---|---:|---:|
| libero_10 | 37/40 (92.5%) | 39/40 (97.5%) |
| libero_goal | 38/40 (95.0%) | 38/40 (95.0%) |
| libero_object | 40/40 (100.0%) | 40/40 (100.0%) |
| libero_spatial | 35/40 (87.5%) | 38/40 (95.0%) |

### Stress

| Suite | Fast-WAM | Task-held-out BTR |
|---|---:|---:|
| libero_10 | 18/40 (45.0%) | 24/40 (60.0%) |
| libero_goal | 35/40 (87.5%) | 39/40 (97.5%) |
| libero_object | 40/40 (100.0%) | 39/40 (97.5%) |
| libero_spatial | 38/40 (95.0%) | 38/40 (95.0%) |

## Per Task

### Clean

| Task | Fast-WAM | Task-held-out BTR |
|---|---:|---:|
| libero_10:8 | 18/20 (90.0%) | 19/20 (95.0%) |
| libero_10:9 | 19/20 (95.0%) | 20/20 (100.0%) |
| libero_goal:8 | 20/20 (100.0%) | 20/20 (100.0%) |
| libero_goal:9 | 18/20 (90.0%) | 18/20 (90.0%) |
| libero_object:8 | 20/20 (100.0%) | 20/20 (100.0%) |
| libero_object:9 | 20/20 (100.0%) | 20/20 (100.0%) |
| libero_spatial:8 | 19/20 (95.0%) | 20/20 (100.0%) |
| libero_spatial:9 | 16/20 (80.0%) | 18/20 (90.0%) |

### Stress

| Task | Fast-WAM | Task-held-out BTR |
|---|---:|---:|
| libero_10:8 | 3/20 (15.0%) | 6/20 (30.0%) |
| libero_10:9 | 15/20 (75.0%) | 18/20 (90.0%) |
| libero_goal:8 | 20/20 (100.0%) | 20/20 (100.0%) |
| libero_goal:9 | 15/20 (75.0%) | 19/20 (95.0%) |
| libero_object:8 | 20/20 (100.0%) | 20/20 (100.0%) |
| libero_object:9 | 20/20 (100.0%) | 19/20 (95.0%) |
| libero_spatial:8 | 18/20 (90.0%) | 19/20 (95.0%) |
| libero_spatial:9 | 20/20 (100.0%) | 19/20 (95.0%) |

## Protocol

The selected model is seed 37 at global gate threshold 0.55. The same checkpoint and threshold are used for all suites and both conditions, without task caps.

Stress LIBERO-10 was split by fixed task/trial ranges for throughput. The ranges are key-disjoint and were locked independently of outcomes; every episode still uses a fresh environment.

Tasks 8-9 are absent from BTR training and Development, but they were observed in earlier local experiments. This is strict model-level task holdout, not a historically untouched benchmark.
