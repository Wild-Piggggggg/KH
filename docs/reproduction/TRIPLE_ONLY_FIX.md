> 历史说明：当前消融定义已更新为 v3（L+G 直接相加、A5 仅实体状态且不预测实体）。完整现行方案和历史目录对应见 [EQ11_ABLATION.md](EQ11_ABLATION.md)。下文保留原实验背景，不作为新七组配置或新成绩。

# Only Triple 路径修正（2026-11-25）

用户明确了论文的 Only Triple 定义：保留 Plain Transformer Encoder + Entity-Aware + 2 LG fusion；训练不使用 entity selector 状态、实体预测来优化其他模块，推理也不依赖 entity selector。Table V 则在同一 triple-only planner 下改变编码器。

之前仅将 Entity / Matching Loss 归零，仍用层级实体选择的四组实验是错误基线，不用于 Table V 或 Table VI 的 Only Triple 行；按用户要求保留其训练及结果作为诊断。

## 修正后的数据流

```
编码器（Table V 按行切换：plain / entity-aware / 1 LG / 2 LG）
  → triple selector（全局实际三元组候选池）
  → triple 预测
```

- 显式配置 `planner_mode: triple_only`，不根据 loss 权重隐式切换模块。
- 训练绕开实体池、entity scorer、entity decoder、entity_to_triple、GT entity 状态与按实体分组的候选约束，仅按 GT triple teacher forcing 训练 triple decoder/scorer。
- 推理采用全局自回归 triple pointer，支持 greedy / beam，不重复选择；候选排除 padding 和 [HOL] 标记。
- entity-aware 编码器的结构信息与 HOL 编码输入仍然保留。禁止的是 planner 的实体选择依赖，不是移除编码器实体结构。
- 只为诊断指标从已预测 triples 推导实体集合，不预测实体来限制 triple 候选。
- 参数结构保留实体模块以保持原权重初始化顺序和旧 checkpoint 兼容，但 triple-only 路径不会调用它们，且它们的 `.grad is None`。

当前数据没有 EOS 标签，因此仍需要一个明确的输出长度规则。新实验固定总 triple budget=40（沿用先前验证选出的 8×5 最大总量），与实体预测无关。它是项目运行约定，不是论文指定的 triple-only 最优长度，也不保证与分组解码有相同的有效输出数量。不用测试集修改这个值。GT triple 标签继续沿用现有按实体分组的顺序，以减少其他变动。

## 运行

`results/ablation_triple_only_20261125`：4 组重新训练，d_model=600、30 epochs、seed=42，GPU 分别为 0 / 1 / 6 / 7：

| GPU | key | 编码器 | planner | Loss |
|---|---|---|---|---|
| 0 | plain | plain | triple_only | Triple |
| 1 | entity_aware | entity-aware | triple_only | Triple |
| 6 | entity_aware_lg1 | entity-aware + 1 LG | triple_only | Triple |
| 7 | entity_aware_lg2 | entity-aware + 2 LG | triple_only | Triple |

Table V 最后一行与 Table VI 第一行复用新的 `entity_aware_lg2`。Table VI 另外两行仍在原目录 `results/ablation_20261125/{plus_entity,plus_matching}`，并明确保留其层级 decoder 和 Matching Loss 可微近似等设置。因此这里比较的是按用户澄清的阶段性模型/训练目标，不能称为“只改标量权重、模型路径完全不变”的消融。

各组验证最优 checkpoint 的选择保持 beam=1；最终测试 beam=5。使用现有 900/112/113 划分。阶段之间的 decoder/候选约束与损失近似差异会随表说明。

运行方式：

```bash
/home/pengzegao/anaconda3/envs/HW/bin/python scripts/run/run_ablation.py \
  --table V --gpus 0 1 6 7 --output-root results/ablation_triple_only_20261125
```

旧训练完成后保留原目录；新结果不会覆盖旧 checkpoint。`scripts/test_triple_only.py` 验证：禁用所有实体模块后仍能训练/解码、改变实体模块参数或 GT entity 不影响 triple 分布、实体参数无梯度、triple 参数有限且非零梯度、beam/greedy 排除 HOL/padding/重复，候选耗尽正确填 -1。四组 32 维小模型端到端冒烟结果已随中间产物清理，不用于正式报告。
