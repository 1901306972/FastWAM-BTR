# RoboTwin BTR 域内训练与 Held-Out 结果

本报告整理正式结果与训练产物。

## 正式结果

正式协议为 `robotwin_btr_domain_v2_balanced_threshold`：

- 环境：RoboTwin `demo_randomized`；
- replan：24；
- 每任务 20 个严格配对 episode；
- 训练和 Development 均不包含三个测试任务；
- 使用同一个 seed-23 checkpoint 和统一阈值 0.55；
- baseline/BTR 按任务、trial、accepted environment seed、初始观测 hash 和
  instruction hash 配对。

| Held-out task | Fast-WAM | RoboTwin BTR | 变化 | 救回 | 破坏 |
|---|---:|---:|---:|---:|---:|
| open_microwave | 8/20 | 10/20 | +2 | 4 | 2 |
| hanging_mug | 9/20 | 10/20 | +1 | 4 | 3 |
| turn_switch | 13/20 | 13/20 | 0 | 0 | 0 |
| **合计** | **30/60** | **33/60** | **+3** | **8** | **5** |

合计四格为 `SS/SF/FS/FF = 25/5/8/22`，exact two-sided McNemar
`p=0.581055`。点估计提高 5 个百分点，但当前 60 个 episode 尚不能证明统计显著。

正式 raw 结果和复算文件位于：

`results/workshop_btr/robotwin_domain_v2/evaluation/`

对应 baseline 和 seed manifest 位于：

- `results/workshop_btr/robotwin_domain_v2/baseline/none/`
- `results/workshop_btr/robotwin_domain_v2/accepted_seed_manifests/`

## 训练数据

| Split | Tasks | Episodes | Boundaries | Harmful | Intentional |
|---|---:|---:|---:|---:|---:|
| Train | 13 | 160 | 2,506 | 693 | 16 |
| Development | 4 | 40 | 1,278 | 560 | 20 |

Train 包含 10 个新采集任务和 3 个 action-diversity anchor 任务；Development
包含另外 4 个任务。三个 held-out task 为 `open_microwave`、`hanging_mug`、
`turn_switch`，没有进入 Train 或 Development。数据审计记录：

- train/development task overlap：0；
- held-out task rows：0；
- duplicate boundary IDs：0。

数据和 raw 采集统一位于：

`results/workshop_btr/robotwin_domain_v1/`

## 训练与选择

- 网络结构保持 `5 -> 128 -> 128 -> 128 -> 2`，dropout 0.1；
- 使用 task/episode-balanced sampling；
- 训练 seeds：11、23、37、53、71；
- checkpoint 按 Development macro-task gate AUC 选择；
- 最终选择 seed 23；
- 阈值 0.55 只使用 task-disjoint Development 的 balanced accuracy 选择；
- held-out outcome 没有用于 checkpoint 或阈值选择。

最终 checkpoint：

`results/workshop_btr/robotwin_domain_v1/training/task_episode_balanced/seed_23/btr_robotwin.pt`

SHA-256：

`eb4555f79c09c1c73526c04ba1229870ec14f8719349d9932426c00d3a08a862`
