> 历史记录：对应结果与代码已按 2026-12-16 修正口径清理，数值仅供背景参照，不再作为当前结论入口。

> 历史说明：当前消融定义已更新为 v3（L+G 直接相加、A5 仅实体状态且不预测实体）。完整现行方案和历史目录对应见 [EQ11_ABLATION.md](EQ11_ABLATION.md)。下文保留原实验背景，不作为新七组配置或新成绩。

> 更新：用户已澄清 Only Triple 不应走实体选择路径。下面是首轮诊断实验的历史记录；正确路径和重跑安排见 [TRIPLE_ONLY_FIX.md](TRIPLE_ONLY_FIX.md)。首轮四组 triple-loss-only 结果不用于 Table V / VI Only Triple。

# Table V / VI 消融复现实验（2026-11-25）

远程项目：`/home/pengzegao/KH2/KH`。检查时仅有主实验和 smoke 结果，尚无 Table V/VI 消融结果。

## 论文设置与运行配置

Table V 的四行均仅使用 Triple Loss。Table VI 固定两层 LG fusion，依次增加 Entity Loss 和 Matching Loss。因此两表共有 6 个不同配置，V 最后一行与 VI 第一行共用同一训练结果。

| GPU | 运行 key | entity-aware | LG fusion | Triple / Entity / Matching loss |
|---|---|---|---:|---|
| 0 | plain | False | 0 | 1 / 0 / 0 |
| 1 | entity_aware | True | 0 | 1 / 0 / 0 |
| 2 | entity_aware_lg1 | True | 1 | 1 / 0 / 0 |
| 3 | entity_aware_lg2 | True | 2 | 1 / 0 / 0 |
| 4 | plus_entity | True | 2 | 1 / 1 / 0 |
| 5 | plus_matching | True | 2 | 1 / 1 / 1 |

共享设置：d_model=600，2 层、2 attention heads，dropout=0.2，AdamW lr=1e-4，batch_size=8，30 epochs，seed=42。每个 epoch 按验证集 CS F1 选择 checkpoint。训练期间 greedy 评测，最后 beam=5 评测。

所有行固定使用之前主实验在验证集选出的 max_entities=8、triples_per_entity=5，不逐组搜索，不按测试集结果修改参数。沿用已有数据 train/val/test=900/112/113（官方 valid 顺序重划分），不是论文完整数据，不能直接把绝对值当作论文全量复现结果。

## 本次修正

- 旧 `run_ablation.py` 的 Table V 默认启用三种损失，Table VI 则默认只有 1 层 LG fusion；现按论文的消融设置显式覆盖。
- `n_fusion=0` 旧代码始终返回 global 输出，entity-aware 开关实际上不影响结果；现在 entity-aware 使用 local 输出，plain 使用 global 输出。
- 修复 local mask 在 padding query 上没有可见 key 的问题，避免评测 fastpath 产生 NaN；padding 输出置零。
- 旧 planner 的预测索引实际返回 teacher-forcing 标签（padding 还被 clamp 成 0），旧 Matching Loss 只在整数索引上计算，无梯度。现在保留 teacher-forcing 输入，但返回真实 argmax 预测；训练时 Matching Loss 改为“预测分布的期望实体 ID 的分组平方差”这一可微近似。GT 只用于分组对齐。
- Eq.14 的 p 改为候选实体总数，旧代码用了 GT 选中实体数。
- 交叉熵对 padding 改用 masked_fill，避免 masked -inf 与 0 相乘产生 NaN；训练遇非有限损失立即报错。

Matching Loss 的可微近似属于明确的实现选择，论文没有交代离散索引 map/argmax 的梯度估计方式。当前 constrained 模式中，三元组分布的实体归属已被硬约束，匹配项主要约束实体指针。仅 Triple Loss 时，实体 scorer 没有直接实体监督，保留现有层级 planner 结构。

继续沿用现有 LG fusion 的重复门控实现，未改成逐次重新运行 local/global encoder。词表和数值分桶也继续沿用原先从所有 split 输入构建的设置，属于 transductive 预处理；保留这些差异以便与本项目主实验对照。当前只跑 seed=42，不声称复现论文的多随机种子方差。

## 运行和查看

使用环境 `/home/pengzegao/anaconda3/envs/HW/bin/python`。

```bash
cd /home/pengzegao/KH2/KH
nohup /home/pengzegao/anaconda3/envs/HW/bin/python -u scripts/run/run_ablation.py \
  --gpus 0 1 2 3 4 5 --output-root results/ablation_20261125 \
  > results/ablation_20261125.supervisor.log 2>&1 < /dev/null &
```

运行器为每张卡启动独立进程，并限制 CPU 线程数；SSH 断开后继续执行。输出目录已存在时拒绝覆盖。所有训练结束后自动汇总两张表。

- `results/ablation_20261125/manifest.json`：参数、GPU、源码和数据 SHA256、Git HEAD、supervisor PID。
- `source_snapshot/` 和 `source.diff`：本次源码快照及已跟踪文件差异。
- `<key>/status.json`：PID、GPU、运行状态、开始/结束时间、退出码。
- `<key>/process.log` / `<key>/logs/train.log`：训练和验证集进度。
- `<key>/checkpoints/best.pt`：验证集最优权重。
- `<key>/tables/summary.json`：30 轮历史与最终测试指标。
- `summary.json` / `tables.md`：汇总结果；尚未结束的实验不会填入指标。

可手动刷新汇总（不会启动训练）：

```bash
/home/pengzegao/anaconda3/envs/HW/bin/python scripts/run/run_ablation.py \
  --collect-only --output-root results/ablation_20261125
```

冒烟检查（32 维、2 epochs、每轮 2 个 batch）不能用于论文比较，其目录已随
中间产物一并清理。修改前源文件备份与自检记录同样已清理；需要复现时用
`git log` 取回历史版本。旧主实验 `results/run_main`（属旧的小数据集
`data/local`）及其归档 `results/_archive/run_main/` 已于 2026-12-04
随数据集一并删除。

> **数据集变更**：本文件描述的是基于旧小数据集 `data/local`
> （900/112/113）的消融，该数据集已删除。当前唯一数据集是自行抓取重建的
> 大数据集 `data/rebuild_rotowire_fg_ablation_all_present`（5162/1125/1119），
> 对应的七组结果见 `results/ablation_v3_20261125/`，配置见
> `configs/ablation/v3/`。

验证：`scripts/test_model.py` 现有检查，以及 `scripts/test_ablation.py` 的同权重跨实体隔离、padding 数值稳定性、真实数据 Matching Loss 梯度和 loss 开关检查。
