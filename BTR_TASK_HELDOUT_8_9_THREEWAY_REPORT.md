# Task-Held-Out LIBERO: Fast-WAM / Naive Blend / BTR

This addendum compares all three methods on the same tasks 8-9 cohort. Fast-WAM and BTR rows are reused from the frozen parent evaluation; only the preregistered naive-blend rows are new.

## Main Results

| Condition | Fast-WAM | Naive Blend | BTR | Naive delta | BTR delta |
|---|---:|---:|---:|---:|---:|
| clean | 150/160 (93.8%) | 149/160 (93.1%) | 155/160 (96.9%) | -1 | +5 |
| stress | 131/160 (81.9%) | 134/160 (83.8%) | 140/160 (87.5%) | +3 | +9 |
| combined | 281/320 (87.8%) | 283/320 (88.4%) | 295/320 (92.2%) | +2 | +14 |

## Paired Outcomes

`SS/SF/FS/FF` is relative to the first and second methods in each row. The p-value is the exact two-sided McNemar test over discordant pairs.

| Condition | Comparison | SS/SF/FS/FF | Rescued | Destroyed | Net | McNemar p |
|---|---|---:|---:|---:|---:|---:|
| clean | Fast-WAM -> Naive Blend | 142/8/7/3 | 7 | 8 | -1 | 1 |
| clean | Fast-WAM -> BTR | 149/1/6/4 | 6 | 1 | +5 | 0.125 |
| clean | Naive Blend -> BTR | 147/2/8/3 | 8 | 2 | +6 | 0.109375 |
| stress | Fast-WAM -> Naive Blend | 118/13/16/13 | 16 | 13 | +3 | 0.711071 |
| stress | Fast-WAM -> BTR | 127/4/13/16 | 13 | 4 | +9 | 0.0490417 |
| stress | Naive Blend -> BTR | 126/8/14/12 | 14 | 8 | +6 | 0.286279 |
| combined | Fast-WAM -> Naive Blend | 260/21/23/16 | 23 | 21 | +2 | 0.880396 |
| combined | Fast-WAM -> BTR | 276/5/19/20 | 19 | 5 | +14 | 0.00661075 |
| combined | Naive Blend -> BTR | 273/10/22/15 | 22 | 10 | +12 | 0.0501025 |

## Per Suite

### Clean

| Suite | Fast-WAM | Naive Blend | BTR |
|---|---:|---:|---:|
| libero_10 | 37/40 (92.5%) | 38/40 (95.0%) | 39/40 (97.5%) |
| libero_goal | 38/40 (95.0%) | 38/40 (95.0%) | 38/40 (95.0%) |
| libero_object | 40/40 (100.0%) | 38/40 (95.0%) | 40/40 (100.0%) |
| libero_spatial | 35/40 (87.5%) | 35/40 (87.5%) | 38/40 (95.0%) |

### Stress

| Suite | Fast-WAM | Naive Blend | BTR |
|---|---:|---:|---:|
| libero_10 | 18/40 (45.0%) | 25/40 (62.5%) | 24/40 (60.0%) |
| libero_goal | 35/40 (87.5%) | 38/40 (95.0%) | 39/40 (97.5%) |
| libero_object | 40/40 (100.0%) | 40/40 (100.0%) | 39/40 (97.5%) |
| libero_spatial | 38/40 (95.0%) | 31/40 (77.5%) | 38/40 (95.0%) |

## Per Task

### Clean

| Task | Fast-WAM | Naive Blend | BTR |
|---|---:|---:|---:|
| libero_10:8 | 18/20 (90.0%) | 19/20 (95.0%) | 19/20 (95.0%) |
| libero_10:9 | 19/20 (95.0%) | 19/20 (95.0%) | 20/20 (100.0%) |
| libero_goal:8 | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) |
| libero_goal:9 | 18/20 (90.0%) | 18/20 (90.0%) | 18/20 (90.0%) |
| libero_object:8 | 20/20 (100.0%) | 19/20 (95.0%) | 20/20 (100.0%) |
| libero_object:9 | 20/20 (100.0%) | 19/20 (95.0%) | 20/20 (100.0%) |
| libero_spatial:8 | 19/20 (95.0%) | 20/20 (100.0%) | 20/20 (100.0%) |
| libero_spatial:9 | 16/20 (80.0%) | 15/20 (75.0%) | 18/20 (90.0%) |

### Stress

| Task | Fast-WAM | Naive Blend | BTR |
|---|---:|---:|---:|
| libero_10:8 | 3/20 (15.0%) | 8/20 (40.0%) | 6/20 (30.0%) |
| libero_10:9 | 15/20 (75.0%) | 17/20 (85.0%) | 18/20 (90.0%) |
| libero_goal:8 | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) |
| libero_goal:9 | 15/20 (75.0%) | 18/20 (90.0%) | 19/20 (95.0%) |
| libero_object:8 | 20/20 (100.0%) | 20/20 (100.0%) | 20/20 (100.0%) |
| libero_object:9 | 20/20 (100.0%) | 20/20 (100.0%) | 19/20 (95.0%) |
| libero_spatial:8 | 18/20 (90.0%) | 13/20 (65.0%) | 19/20 (95.0%) |
| libero_spatial:9 | 20/20 (100.0%) | 18/20 (90.0%) | 19/20 (95.0%) |

## Intervention Coverage

Boundary counts differ after the first intervention because closed-loop trajectories diverge.

| Condition | Method | Boundary rows | Repairs | Repair rate | Episodes repaired |
|---|---|---:|---:|---:|---:|
| clean | Naive Blend | 2866 | 2866 | 100.00% | 160/160 |
| clean | BTR | 2678 | 348 | 12.99% | 97/160 |
| stress | Naive Blend | 7411 | 7411 | 100.00% | 160/160 |
| stress | BTR | 6853 | 2657 | 38.77% | 160/160 |

## Integrity Audit

- Each condition contains 160 exact three-method keys: four suites, tasks 8-9, and trials 0-19.
- All seed, environment seed, renderer sample count, initial-state hash, initial-observation hash, plan-0 observation/input hashes, plan-0 raw-action hash, replan, and observation-jitter fields match across all three methods.
- All 10,277 naive boundary rows are contiguous within episode, marked `repaired=1` with strength 1.0, and contain no BTR probability or gate value.
- Naive Blend uses no BTR checkpoint or threshold. It applies `naive_blend(..., blend_steps=5, gripper_index=6)` at every eligible noninitial boundary; the implementation restores the raw gripper coordinate after blending.
- Clean uses replan 10 and OJ 0; Stress uses replan 5 and OJ 8. Both use episode seeds 20280101-20280120 and a fresh environment per method/trial.

## Conclusion

Unconditional smoothing is not sufficient on this cohort. It changes Fast-WAM from 281/320 to 283/320 (net +2, exact McNemar p=0.880396): it helps Stress but gives back accuracy on Clean and substantially hurts Stress Spatial. BTR reaches 295/320, a net +14 over Fast-WAM (p=0.00661075), while repairing a selective subset of boundaries. BTR also exceeds Naive Blend by 12 successes; the paired p-value is 0.0501025.

The claim is limited to this locked model-level task-held-out cohort. Tasks 8-9 were excluded from BTR training and development, but their outcomes had been seen in earlier local experiments, so this is not a historically untouched benchmark.
