# 论文一致性审计：训练与推理解码逐项比对（2026-12-15）

> 基准：仓库内文档引用的 Liu et al. 2025 SKH 论文规格（§IV-A/IV-B/IV-C/IV-D/V-C、
> Eq.2/4/5/8/11/12/14、Table V/VI）。注意：工作区内 `paper/` 目录的 PDF
> 实际内容为 RA-MoE 论文，与文件名及 SKH 主题不符，无法用作校对源；
> 本审计以 KH 仓库内已沉淀的论文规格（README、`src/skh/` docstring、`eval_final.py`
> 的 Table VI 参考值）为基准。**建议补入正确的 SKH PDF 后复核 §IV-C 的两处歧义。**
>
> 结论一句话：主干结构（嵌入 Eq.2、LG 编码器、双指针、损失）与论文同构，
> 但训练/推理之间存在 **7 处实质不一致**，其中 3 处在旧 checkpoint 上
> 可直接量化为性能损失；均已修复（下文逐项标注），新配置见
> `configs/main/rotowire_paperfix.yaml`。

## 0. 已量化证据（同一旧 checkpoint，只改解码）

基线 checkpoint：`results/main/rotowire_20261214/rotowire_main__baseline__s42/best.pt`
（epoch 2，val CS F1 记录 53.30）。在验证集（1125 样本）上：

| 解码设置 | 修复前 val CS F1 | 仅推理侧修复后 | Δ |
|---|---:|---:|---:|
| beam=1, max_entities=8, triples_per_entity=5 | 53.30 | **55.71** | +2.41 |
| beam=5, max_entities=8, triples_per_entity=5 | 55.75 | **58.64** | +2.89 |
| beam=1, max_entities=12, triples_per_entity=5 | 53.54 | 52.06 | −1.48 |

第三行是关键的诊断信号：修复前 `max_entities=12` 看起来"更好"，
其实是因为允许重复选同一实体、绕过束缚在 8 个槽位上的预算；
修复（无放回）后扩大预算立刻变差——说明**最优实体数不是越大越好，
而是必须靠停止判据/概率阈值决定**（见 D1）。

重复诊断（修复前）：`max_entities=8` 时 773/1125（69%）样本的实体序列含重复，
多选出 1,041 个冗余实体槽位；`max_entities=None` 时每个样本重复 20,528 次冗余。
修复后：重复行数 = 0。

## 1. 推理侧不一致（D1–D3，已修，均有直接增益证据）

### D1 实体解码允许重复选择（与训练监督语义矛盾）
- 旧：`_decode_entity_sequence`（`planner.py`）每步对全池 argmax，从不屏蔽
  已选实体。训练时 GT 实体序列无重复（集合选择），推理却可重复选，
  69% 样本出现重复 → 等于浪费 `max_entities` 预算、压低实际覆盖的实体数，
  constrained 路径因此系统性少选三元组。
- 利弊：重复选择使"调大 `max_entities`"成为虚假的调参旋钮（§0 第三行），
  掩盖了真正的问题——**没有停止判据**。
- 修复：维护 `taken` 掩码，无放回解码；已解码完的样本冻结状态。
  与 `eq11_global`/`entity_joint` 路径原有的无放回实现对齐。

### D2 贪心三元组发射不是自回归的（训练/推理状态更新不一致）
- 旧：`_emit_entity_triples` 对每组候选用**同一个** `s_k` 一次打分、
  按分数排序取 top-k，组内 k 条三元组共享同一状态；只在组结束后用
  最高分那条更新一次状态。训练时却是逐条 teacher-forcing：
  每步 `s_k = Decoder(s_k) + h_{picked}`。
- 后果：推理时组内第 2..k 条三元组用的是训练中从未出现过的
  "未更新状态"，且 top-k 排序无条件独立性——与训练分布错位。
- 修复：组内逐条自回归发射（每取一条就更新 `s_k` 并从剩余候选里重打分），
  与训练的逐条更新一致；同时 `[HOL]` 标记不再作为三元组候选（见 D4）。

### D3 beam 解码未注入实体状态（Eq.11 在 beam 路径缺失）
- 旧：`beam_decode` 直接用 `triple_init` 初始化 `s_k`，Eq.11 的实体状态
  耦合只在 greedy 路径存在。论文推理用 beam=5（§V-C），
  意味着论文配置下 Eq.11 实际从未生效——但本地 greedy 评测带 Eq.11，
  于是**按验证集 greedy 选的 checkpoint 与最终 beam 测试的模型不是同一个**。
- 修复：beam 前先跑一遍与 greedy 相同的实体解码（相同预算/停止判据），
  把 `entity_to_triple(s_e)` 注入每个 beam 的初始状态（只注入一次）。

## 2. 训练侧不一致（T1–T3，已修，待重训验证）

### T1 Eq.11 实体状态被重复累加（t 倍放大）
- 旧：三元组分支每步都执行 `s_k = s_k + entity_to_triple(s_e)`，
  到第 t 步实体状态已累加 t 次，量级随 t 线性增长（GT 三元组平均 44 条），
  逐渐淹没三元组解码器自身的状态。`_forward_global_triples`
  与 `_decode_global_triples` 有同样问题（三者均已改）。
- 论文 Eq.8/Eq.11 的语义是状态递推中耦合一次。
  修复：仅在三元组解码器初始化时注入一次。

### T2 constrained 训练约束与分组推理解码不对齐
- 旧：`_apply_entity_constraint` 允许第 t 步的候选为"截至第 t 步实体分支
  已选出的实体并集"——而推理是逐实体分组发射，当前组之外的实体三元组
  那一刻永远不会被发射。训练约束放行了推理中不存在的候选，
  且 `target_pos` 强制放行 GT 目标使"owner 未被选中"的惩罚被绕过。
- 修复：步 t 只允许当前 GT owner 名下的三元组（与分组发射一致）；
  注意这也使训练等价于按当前实体条件解码，实体分支错误通过
  `L_e`/`L_m` 而非硬掩码路径影响三元组——见 §4 遗留问题。

### T3 Local/Global 编码器、两个解码器参数被意外绑定
- 旧：`encoder.py` 把一个 `TransformerEncoderLayer` 模板同时传给
  `local_encoder` 与 `global_encoder`，`nn.TransformerEncoder` 直接复用
  同一模块对象 → 两分支权重完全共享（实测共享参数张量数与分支参数一致）。
  `planner.py` 的 entity/triple decoder 同样如此。
- 影响：论文中 local/global、entity/triple 是独立模块；绑定使
  "LG 融合"研究的对象失真——Table V 的逐行差异里混进了
  "共享权重实际只训练了一个编码器"这一因子，这与既往报告中
  "LG 组件方向不稳、无法判定"相一致。
- 修复：`copy.deepcopy` 后再建第二分支（已验证共享张量数 = 0）。
  **注意：这会改变参数量与既有所有结果的可比性，历史消融数字
  不能与修复后直接对比，需重跑基线。**

## 3. 数据/配置侧不一致（C1–C3）

### C1 词表与数值分桶在 train+val+test 上构建（transductive 泄漏）
- 旧：`train.py` 用全量样本建词表/算 bucket 边界。测试集独有 token
  因此拥有被训练过的 embedding 行，val/test 独有数值影响分桶边缘。
  本地实测：全量 vocab 1246，train-only vocab 1233（差 13 个 token）。
- 修复：仅用 train 构建；checkpoint 保存 `vocab_itos`，
  `eval_final.py`/`tune_decode.py` 优先读 checkpoint 内的词表/分桶，
  保证评测词表与训练时逐字一致。代价：未见 token 走 UNK（更严格、更诚实）。

### C2 LG 融合heads 是无参数恒等映射，n_fusion=1/2 在 parallel 模式下等价
- `AttentionFusion` 只有 `sigmoid(L+G)` 门控、无任何可学习参数；
  parallel 模式下 N 个"独立融合头"算的是同一个函数、取平均 = 只算一次。
  实测：同种子下 lg1 与 lg2 在 parallel 下输出仅因控制流差异而不同，
  结构等价。这解释了 Table V 中 LG1/LG2 差异始终在噪声带内的现象。
- 修复（未改代码，改配置口径）：`rotowire_paperfix.yaml` 保持
  `n_fusion=1`，并明确记录：要研究"融合层数"，必须先给融合头加参数
  或改用 cascade 模式，否则该消融项无意义。此项留作后续实验，
  不在本轮改动中（避免一次改动太多不可归因）。

### C3 解码预算长期用 max_entities=8 / triples_per_entity=5 的固定值
- 实测分布：GT 实体数 mean 8.7、p90=13、max=19；每 GT 实体三元组数
  mean 5.07、p90=9；候选三元组 626/样本。cap=8/tpe=5 与分布上界不匹配，
  且历史上是在"重复选实体"的错误解码下调出来的（§0）。
- 本轮：新配置仍用 8/5 以便与历史基线对比；修复后应在验证集上
  按新解码重新网格搜索，并优先引入**置信度停止**（见 §4）。

## 4. 遗留问题（本轮未改，记录在案）

1. **没有真正的停止判据**：实体/三元组序列长度完全由外部预算决定。
   论文未描述 EOS 机制（本项目数据亦无 EOS 标签）。无放回修复后，
   扩大预算立刻变差（§0），说明下一步应加
   "概率/熵阈值停止"并在验证集上调阈值，而不是调硬上限。
2. **constrained 训练在当前 owner 约束下，实体分支预测错误不再经掩码
   影响三元组损失**：实体错误只通过 `L_e`/`L_m` 被惩罚。
   若希望训练更贴近推理，可考虑 scheduled sampling（以预测实体
   代替 GT owner 做约束）——这是比本轮更激进的改动，留作单独实验。
3. **过拟合仍是主瓶颈**：历史多 seed 曲线显示 val F1 在 ep1–2 见顶后
   单调下降（best checkpoint 几乎都在 epoch 1–2）。本轮新配置加了
   `early_stop_patience: 6` 仅缩短无效训练，不解决过拟合本身；
   正则扫描（dropout/weight_decay/d_model）与多 seed 配对仍是首要实验。
4. **本地 CS 是记录下标集合比较，论文 CS 从生成文本抽取**，数值不可直接对齐
   （既往文档已有记录，此处仅重申）。

## 5. 本轮改动文件清单

| 文件 | 改动 |
|---|---|
| `src/skh/models/planner.py` | D1 无放回实体解码；D2 组内自回归发射；D3 beam 注入实体状态；T1 Eq.11 只注入一次（训练/全局前向/全局解码）；T2 约束改为当前 owner；T3 解码器解绑；`[HOL]` 不作候选 |
| `src/skh/models/encoder.py` | T3 local/global 解绑（deepcopy） |
| `src/skh/models/hunter.py` | 注入 `hol_positions` 供候选掩码使用 |
| `scripts/train.py` | C1 词表/分桶仅 train |
| `scripts/eval/eval_final.py`, `scripts/eval/tune_decode.py` | 优先使用 checkpoint 保存的词表与分桶 |
| `scripts/tests/test_model.py` | 更新约束语义的期望用例 |
| `configs/main/rotowire_paperfix.yaml` | 新增：与主配置完全一致 + `early_stop_patience: 6`，输出到 `results/paperfix_20261215/` |

自检：`test_model.py`、`test_unconstrained_path.py`、`test_ablation.py`、
`test_triple_only.py`、`test_chain_configs.py` 全部通过。

## 6. 待验证

- 改进版完整训练（seed 42，配置同主实验 + 早停 patience=6；epoch 22 因
  连续 6 轮未改善而早停，最优 epoch=16）已完成：
  **test CS F1 = 57.33（P 56.89 / R 57.77），val CS F1 = 57.42，
  Entity F1 = 76.40**，结果见
  `results/paperfix_20261215/rotowire_paperfix__s42/tables/summary.json`。
  对照：修复前同 seed 基线 test 54.96（多 seed 均值 53.71±0.86），
  即使考虑口径变化（T3 解绑、C1 词表），57.33 已超出旧基线
  均值约 4 个旧-seed 标准差，且方向与 §0 的同-checkpoint
  解码对照（+2.89）一致，说明增益主要来自一致性修复而非选点运气；
  正式结论仍需新基线多 seed（≥3）复核。
- 建议的后续顺序：① 新基线多 seed；② 验证集重搜解码预算（置信度/熵停止已验证无效并移除，见§7）；
  ③ 融合头参数化后再做 LG 层数消融；④ scheduled sampling 单独实验。


## 7. 解码预算重搜与置信度/熵停止（2026-12-16，已回退）

> **2026-12-16 更新：置信度/熵停止机制已彻底移除。** 实验结论见下表；
> 代码中 `entity_min_prob`/`entity_max_entropy`/`triple_min_prob`/
> `triple_max_entropy` 参数、`_norm_entropy` 辅助函数及实体/三元组/beam
> 中的停止分支均已删除，`greedy_decode`/`beam_decode`/`hunter.decode`
> 恢复为纯预算解码（仅保留无放回选实体、组内自回归发射、Eq.11 状态
> 注入等一致性修复）。下文保留实验记录以免重复尝试。

实验记录（paperfix seed42 best checkpoint，验证集选参、测试集只评一次；
多 seed 按要求未跑）：

验证集（1125 样本，beam=1 搜索、beam=5 复核）主要结果：

| 配置 | beam | Val CS F1 | 说明 |
|---|---:|---:|---|
| maxE=8, tpe=5（旧预算） | 1 | 57.42 | 基线 |
| maxE=8, tpe=5 | 5 | 58.12 | beam 增益 |
| maxE=12/14, tpe=5 | 1 | 54.23 / 50.91 | 预算越大越差，证伪“靠上限补召回” |
| 实体 min_prob≥0.03（cap16） | 1 | ≈42.9 | 实体概率整体偏平，单阈值不可用 |
| 实体 max_entropy≤0.85（cap16） | 1 | ≈42.0 | 同上，实体熵停止不成立 |
| 三元组 max_entropy=0.35, maxE=9,tpe=5 | 1 | 58.48 | 仅 greedy 边际有效（+~1） |
| 三元组 max_entropy=0.3, maxE=9,tpe=5 | 5 | 47.86 | beam 下失效（束间熵不可比），弃用 |
| **maxE=10, tpe=4** | **5** | **58.55** | **验证集最优，选定（纯预算）** |

结论：置信度/熵停止仅在 greedy 下有边际收益且与 beam search 不兼容，
无校准的阈值停止不如纯预算；已移除。最终采用“beam=5 + 更大实体上限
+ 更小的每实体三元组上限”的纯预算配置，验证集 P/R 更平衡（58.04/59.08）。

测试集（选定配置，只评一次，移除机制后复跑结果不变）：

| split | 配置 | CS P | CS R | CS F1 | Entity F1 |
|---|---|---:|---:|---:|---:|
| valid | beam5, maxE=10, tpe=4 | 58.04 | 59.08 | 58.55 | 78.69 |
| test | beam5, maxE=10, tpe=4 | 57.08 | 57.96 | 57.52 | 77.78 |

相对修复后原预算（test 57.33），测试集 +0.19。增益较小，建议视为
方向性结果。选定解码参数已写回 `configs/main/rotowire_paperfix.yaml`
（`max_entities: 10`、`triples_per_entity: 4`），测试明细见
`results/paperfix_20261215/rotowire_paperfix__s42/tables/test_chosen_decode.json`。
