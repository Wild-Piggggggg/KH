# 实验规范（Experiment Conventions）

本文件是本仓库的**强制约定**：配置、脚本、结果目录与实验记录的命名和存放都必须遵守。
任何新增实验在提交前都应逐条对照本规范。

---

## 1. 目录职责

| 目录 | 放什么 | 不放什么 |
|---|---|---|
| `configs/` | 可直接运行的 YAML 配置 | 临时调试配置、输出结果 |
| `scripts/` | 可执行脚本 | 一次性数据产物 |
| `scripts/tests/` | 自检/回归脚本（`test_*.py`） | 会启动训练的脚本 |
| `docs/` | 方法、复现过程、规范文档 | 代码 |
| `results/` | 训练输出（不提交 git） | 手工整理的报告 |
| `src/skh/` | 模型与数据源码 | 实验脚本 |

## 2. 配置命名

```
configs/<类别>/<主题>_<变体>.yaml
```

- `<类别>` 只能是以下之一：
  - `main/`      —— 论文主实验配置
  - `ablation/`  —— 消融实验（按版本分子目录，如 `ablation/v3/`）
  - `embedding/` —— 预训练语义初始化 / PCA 等 embedding 扩展
  - `legacy/`    —— 历史配置，仅供参考，不再作为新实验入口
- `<主题>` 用小写下划线，描述任务或模型，如 `rotowire`、`mpnet`、`qwen3`。
- `<变体>` 描述与同类基准的唯一差别，如 `pca_a7`、`raw_a7`、`plain`、`plus_matching`。

**禁止**：把编码器名、消融行号、维度、日期混在同一个文件名的不同位置（如旧的 `mpnet_pca_a7` 可以，但 `rotowire_qwen3_pretrained` 这种"任务+模型+状态"堆叠只允许出现在 `legacy/`）。

## 3. 配置内容约定

- `output_dir` 一律写**相对 `KH/` 根目录的路径**，禁止绝对路径（如 `/home/...`）。
- 同一消融内的配置只允许在这些字段上不同：`output_dir`，以及该消融唯一要研究的变量
  （如 `pretrained_*`、`n_fusion`、`w_entity`、`w_matching`、`planner_mode`）。
- 消融配置必须以 `configs/ablation/v3/plus_matching.yaml` 或对应的基准行为底版，逐项对比后方可提交。
  仓库提供 `scripts/tests/test_ablation_configs.py` 做机器检查。

## 4. 结果目录命名

```
results/<类别>/<主题>_<YYYYMMDD>/<消融行>__<唯一变量>__s<seed>/
```

- `<类别>`：`main/`、`ablation/`、`embedding/`、`archive/`（历史归档）。
- `<YYYYMMDD>`：实验启动日期，一旦生成不再改名（便于溯源）。
- `<消融行>`：与配置文件名一致（如 `plus_matching`）。
- `<唯一变量>`：该次运行相对基准唯一改变的变量（如 `baseline`、`pretrained`、`mpnet_pca`）。
- `s<seed>`：随机种子，**必须写出**，即使只有 seed 42。

示例：`results/embedding/mpnet_pca_600_20261210/plus_matching__mpnet_pca__s42/`

## 5. 实验记录要求

每次正式实验（会被引用到文档或结论的）必须产出并保留：

1. `config.json` —— 实际生效的完整配置（训练脚本自动写盘）。
2. `tables/summary.json` —— 含 `history`（逐 epoch 指标）与 `test_metrics`。
3. `logs/train.log`。
4. 若做对照，必须记录**基准结果来源路径**，且基准与实验的 `seed`、`epochs`、`batch_size`、
   解码预算等逐项一致。

## 6. 结论与显著性

- **单 seed 结果不得写成"提升/有效"。** 只允许写"方向为正，未达显著"。
- 必须同时报告：逐 epoch 验证指标的均值与标准差、最优 checkpoint 的验证与测试指标。
- 若要声称某组件带来提升，至少需要：
  - 多个 seed（≥3，理想 5）的配对比较；或
  - 固定 epoch 评估 / 全 epoch 测试评估，绕开"验证集最高点"的选择效应。
- 不同配置间的比较必须是**配对**的（同 seed、同数据、同解码预算）。

## 7. 与论文对照

- 任何偏离论文实现的设置（损失近似、解码预算、transductive 词表、自加超参等）必须在
  对应配置或结果旁注明，并汇总在 `docs/reproduction/` 中。
- 复现数值与论文表格的差异不得用"数据集不同"一句带过，必须说明差异来源。

## 8. 提交前检查清单

- [ ] 配置在 `configs/<类别>/` 下，命名符合第 2 节。
- [ ] `output_dir` 是相对路径，且符合第 4 节。
- [ ] 消融配置与基准的差异仅限唯一变量（`scripts/tests/test_ablation_configs.py` 通过）。
- [ ] `scripts/tests/` 全部自检通过。
- [ ] 文档里的结果标注了 seed 数与是否显著。

---

## 9. 当前有效结果（2026-12-16 清理后）

- 主实验：`results/paperfix_20261215/rotowire_paperfix__s42/`，配置 `configs/main/rotowire_paperfix.yaml`。
- 链式消融：`results/ablation/paperfix_chain_20261216/<配置>__s42/`，配置 `configs/ablation/constrained_chain/`。
- 旧的 v3、multiseed、pretrained embedding 与旧链式 `results/` 已移出工作区，不再作为有效结果引用；历史数字只在明确标注“历史”的文档中作为背景出现。
