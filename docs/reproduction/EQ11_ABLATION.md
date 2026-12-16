> 历史记录：对应 v3 结果已清理；Eq.11 修正后的验证以 `scripts/tests/test_eq11_global.py`（已归档）及修正后链式结果为准。

# 当前消融方案：L+G 直接相加、实体状态与实体预测分离

版本 `ablation_v3_sum_state_only`。状态：修改和验证代码，准备审阅文件；用户确认前不启动训练。先修改本地交互板，随后修改远程代码。

## (a)(b)：编码器四组

| 组 | key | Global | Local Entity Attention | 输出方式 | planner / loss |
|---|---|---|---|---|---|
| A1 | plain | 开 | 关 | H=G | 仅 triple / L_k |
| A2 | entity_aware | 开 | 开 | **H=L+G，直接逐元素相加，无缩放** | 仅 triple / L_k |
| A3 | entity_aware_lg1 | 开 | 开 | 1 次 LG Attention Fusion | 仅 triple / L_k |
| A4 | entity_aware_lg2 | 开 | 开 | 2 次 LG Attention Fusion | 仅 triple / L_k |

Local 使用同实体块状 mask；Global 保留跨实体 attention。A2 不取单独 Local、不取平均、不启用 sigmoid 门控。所有输出仍为 [B,T,d_model]。

## (c)(d)：固定 A4 编码器的四阶段

| 阶段 / 组 | mode | 实体池 / decoder | Eq.11 | entity scorer / 实体预测 | 训练损失 |
|---|---|---|---|---|---|
| C1 = A4 | triple_only | 绕过 | 关 | 绕过 / 无 | L_k |
| C2 = A5 entity_state | entity_state_only | 执行 | 开 | **完全不调用 / 无** | L_k |
| C3 = A6 plus_entity | entity_joint | 同 A5 | 开 | 执行 / 有 | L_k+L_e |
| C4 = A7 plus_matching | entity_joint | 同 A5 | 开 | 执行 / 有 | L_k+L_e+L_m |

总计 **7 个独立配置**，A4 同时是编码器末行和选择器首行。A7 包含 Fig.2 全部 Hunter 组件和三种损失；Template Conversion / LM 不在这轮 record-index CS 消融范围。

## 只提供状态的可执行定义

A5 训练和推理均不调用 entity_scorer、不进行 argmax/softmax 实体预测、不读取 GT entity，不注入选中实体 embedding。它只运行：

```
H → gather [HOL] → entity self-attention → H_e
s_e(0) = entity_init
s_e(t+1) = entity_decoder(s_e(t), H_e)
最终 s_e → entity_to_triple → 每步加入 triple 状态 → 全局 triple pointer
```

实体 latent decoder 更新次数固定为该样本**输入实体数**；它只取自输入 entity_pad_mask，不使用目标实体数量或标签。batch 内已达到各自次数的样本冻结状态。训练/推理完全同一规则。这个递推长度是项目显式约定，不宣称论文指定了此种无预测消融的步数。GT triple 仍仅用于 triple teacher forcing。

A6/A7 复用同一状态递推，每个步骤增加 entity scorer 辅助输出，使用 GT entity 作为交叉熵/匹配损失的**标签**；GT 值或预测实体 embedding 都不反馈到 decoder。这使 A5→A6 只增加预测头执行及 L_e，而不改变状态递推。训练辅助输出按 GT 序列有效长度对齐；推理根据该辅助 head 各步分布预测至多 8 个不重复实体。这个 8 是输出实体预算，**不影响隐状态更新次数或 triple 候选**。

训练时状态不 detach。L_k 可训练实体池/self-attention、decoder、init、entity_to_triple；A5 的 entity_scorer 没有调用、没有梯度。A6 的 L_e 训练 scorer；A7 的可微 L_m 同时训练两个分布。A5 的 decode 返回空实体序列，不将反推实体集合冒充实体预测；其 Entity F1/层级指标不作为模型性能解释。A1-A4 为兼容原评测仍可从已选 triple 派生实体集合，只是诊断，非实体 head 输出。

所有组 triple pointer 候选始终为全局实际 triples，排除 HOL/padding；推理排除重复选择。没有额外实体硬过滤。HOL 仍保留在 encoder / triple decoder memory 中。

## 统一实验协议

- 数据为已有重建输入视图 `data/rebuild_rotowire_fg_ablation_all_present`，实际 train/valid/test=5162/1125/1119；不改输入、标签或划分。
- 全组 triple 总预算 max_steps=40；无 EOS，候选耗尽填 -1。A6/A7 entity 输出上限 8。不使用 triples_per_entity。
- d_model=600，2层2头，dropout=0.2，batch=8，AdamW lr=1e-4，30 epochs，seed=42。
- 每轮 beam=1 验证 CS F1 选 checkpoint；最终 beam=5 测试。不用 test 调参数。
- 保留既有 all-split 输入词表/数值边界、重复 LG 门控实现，以及 Matching Loss 的分组期望实体 ID 平方差可微近似。这些实现边界不等价于严格论文全量端到端生成评测。

## 历史实验与新方案的对应

| 历史目录 / 版本 | 原含义 | 在新方案中的地位 |
|---|---|---|
| results/ablation_20261125 | 前四组仅将 loss 权重置零但仍走层级实体路径；后两组带实体硬约束 | 保留诊断/历史（checkpoint 已删），不能作为当前七组结果 |
| results/ablation_triple_only_20261125 | 前四组真正绕过实体 selector；旧 A2 仅 Local | 保留旧 combined_tables（checkpoint 已删），不覆盖，不当作当前 A2 成绩 |
| results/ablation_rebuilt_20261125 | 重建数据的旧配置实验 | 独立保留（checkpoint 已删），不改已有结果 |
| eq11_global_v1 / v2；results/ablation_eq11_review_20261125 | 未训练审阅稿；A5 曾使用 GT entity 并预测实体，v2 A2 曾取平均 | 已被本方案取代；审阅稿目录已清理 |
| **results/ablation_v3_20261125** | **当前七组，H=L+G，A5 状态独立且无实体预测** | **已有训练成绩；配置备份在 `configs/ablation/v3/`** |

> 以上历史目录的 checkpoint 与中间产物已随清理删除；可复现产物
> （manifest / summary / 报告 / config）归档在 `results/_archive/`。

旧路径 constrained / unconstrained / eq11_global 保留以读取旧模型，当前七组 runner 不使用它们。不得把历史数值填入新配置结果，也不得以源码改动后重跑旧 checkpoint 的结果冒充原始实验。

## 入口、验证与审阅文件

```
cd /home/pengzegao/KH2/KH
PYTHONDONTWRITEBYTECODE=1 /home/pengzegao/anaconda3/envs/HW/bin/python -B scripts/run_eq11_ablation.py --prepare-only
```

runner 默认仅准备审阅配置；不带 --launch 就不启动训练进程。当前默认输出改为 results/ablation_eq11_review_20261125，生成 review_manifest.json（training_started=false）、七份 YAML 和 review_source_snapshot。

验证：test_entity_aware_dual.py 确认 L+G 和双分支梯度；test_ablation_v3.py 验证 A5 scorer 完全禁用仍可工作、GT entity 不影响状态、A5/A6 相同权重产生相同 triple 分布/输出、训练与推理递推一致、辅助损失梯度、候选耗尽/padding 和七组前向反向；继续运行现有相关回归检查。只做前向、反向和解码，不执行 optimizer.step、不生成新 checkpoint。
