> 历史记录：解码修复的最终验证以 `docs/reproduction/PAPER_CONSISTENCY_AUDIT_20261215.md` 与修正后结果为准。

# 解码逻辑修复记录

## 背景

主训练跑通后，测试集 CS F1 只有 **25.06**（论文目标 54~57）。追查发现**不是模型没学会**，而是解码阶段存在三处结构性缺陷，其中一处还掩盖了一个影响全局的 NaN bug。

---

## 修复 1（严重）：encoder 输出 NaN

### 现象

`LocalGlobalEncoder` 的输出 `h` 含有大量 NaN（test set 实测 **783600 个**）。

### 根因

`build_global_mask` 只屏蔽了 padding **列**（键方向），没有屏蔽 padding **行**（query 方向）：

```python
mask.masked_fill_(pad_mask.unsqueeze(1), float("-inf"))   # 只屏蔽列
```

对于一个 padding 位置作为 query，它能关注的键集合为空 → softmax 对全 `-inf` 归一化 → **NaN**。NaN 再经残差连接污染整条序列。

更糟的是"修复"方向容易踩坑：**同时屏蔽 padding 行**会让情况更糟（NaN 数量从 78 万涨到 705 万），因为 query 行全 `-inf` 时 attention 内部的 softmax 同样产生 NaN。

### 修复

采用 PyTorch 官方推荐的双 mask 组合：

- **3D `attn_mask`**：只负责块对角结构（local 分支的实体约束），只屏蔽**列**；
- **`src_key_padding_mask`**：负责 padding 的行列屏蔽，PyTorch 会自动把 padding 行输出置零且**不产生 NaN**。

同时把 3D mask 从 float（0 / -inf）改为 bool（True = 屏蔽），消除 PyTorch 的类型不匹配弃用警告。

```python
local   = self.local_encoder(h0,  mask=local_mask,  src_key_padding_mask=pad_mask)
global_ = self.global_encoder(h0, mask=global_mask, src_key_padding_mask=pad_mask)
```

### 影响

NaN 会沿 encoder → planner → 打分函数传播，导致实体打分 `scores` 含 NaN，`argmax` 行为不确定。这是**所有下游指标失真的根因**。

---

## 修复 2（结构性）：三元组序列长度被硬绑到实体数

### 现象

每个样本都精确预测出 **28** 个三元组，而 GT 平均需要 **51.7** 个 → 召回率天花板仅 **17%**。

### 根因

`planner.py` 的 `greedy_decode` 与 `beam_decode` 都有：

```python
n_steps = min(max_t, ent_indices.shape[1])    # ← 三元组步数 = 实体个数
```

constrained 模式下三元组分支每步只允许从"当前实体"的三元组里选，于是**输出长度 ≡ 实体数**。

这与训练标签的结构是矛盾的：`collate.py` 里 GT 三元组是**按实体分组连续存放**的（每个实体拥有一整块三元组，实测平均 5.2 个/实体，最多 16 个）。训练时是"实体 → 它的一整块三元组"，解码时却被强行拆成"第 t 个实体 ↔ 第 t 个三元组"的 1:1 映射。

### 修复

改为**分组感知**解码：

1. 新增 `_entity_blocks()`：把候选三元组按所属实体分组；
2. 新增 `_emit_entity_triples()`：对每个选中的实体，把它名下的三元组**整块取出**，组内按打分降序排列；
3. 三元组序列长度不再与实体数绑定。

---

## 修复 3：beam 路径忽略 `max_triple_steps`

### 现象

实测 `max_steps=128` 与 `max_steps=256` 的输出**完全相同**（都是 991 个预测），说明该参数无效。

### 根因

两处：

- `hunter.decode` 调用 `beam_decode` 时**没有透传** `max_triple_steps`；
- `beam_decode` 内部用 `min(max_steps, ent_indices.shape[1], h.shape[1])` 覆盖，而 `ent_indices.shape[1]` 恒小于前两者。

### 修复

- `hunter.decode` 把 `max_triple_steps` 透传给 `beam_decode`；
- `beam_decode` 的 `max_steps` 语义改为"三元组序列总步数上限"；
- beam 的实体序列与贪心路径**共享同一套实体候选与停止判据**（此前两边各自贪心一次，entity_budget 不一致会导致 beam 内的实体约束锁在错误实体上）。

---

## 修复 4：新增解码期超参（组内 top-k）

### 动机

诊断发现：模型在**实体组内**的排序质量其实很高（GT 三元组通常排在第 0、1、2、3 位），但

- 实体分支总是选满 28 个实体（GT 平均只有 9.9 个）；
- 每个实体有 22~41 个候选三元组，修复 2 会把**全部**取出（GT 只命中 4~7 个）。

### 新增参数

| 参数 | 含义 | 默认 |
|---|---|---|
| `max_entities` | 最多选多少个实体 | None（不限制） |
| `triples_per_entity` | 每个实体最多取多少个三元组（组内 top-k） | None（全取） |
| `entity_budget` | 逐样本的实体停止阈值（选中概率低于此值即停） | None |

这两个是**解码期**超参，不参与训练，在**验证集**上网格搜索确定（`scripts/tune_decode.py`），再原封不动应用到测试集（`scripts/eval_final.py`），避免用测试集调参。

---

## 效果

| 阶段 | 配置 | CS P% | CS R% | CS F1% |
|---|---|---|---|---|
| 修复前 | beam=5（旧解码） | 77.40 | 14.95 | **25.06** |
| 修复 1 后 | beam=5 | 66.84 | 27.47 | 38.93 |
| 修复 2+3+4 后 | beam=5, max_ent=8, tpe=5 | **63.54** | **55.98** | **59.52** |

最终测试集结果（`results/_archive/run_main/tables/final_eval.json`；`results/run_main/`
已归档至 `results/_archive/run_main/`，其 checkpoint 属旧的小数据集，
默认评测路径现指向 `results/ablation_v3_20261125/plus_matching/`）：

```
TEST: CS P=63.54  R=55.98  F1=59.52
      CS-macro F1=59.11 | Entity F1=76.00 | hier F1=86.91
```

解码配置（验证集上网格搜索得到）：`beam=5, max_entities=8, triples_per_entity=5`
（val: P=65.51 R=55.64 F1=60.17）

对照论文 Table VI 最优配置（+ Entity Loss + Matching Loss）：**CS F1 = 57.25**。

| | P% | R% | F1% |
|---|---|---|---|
| 论文 Table VI 最优 | 50.16 | 71.61 | 57.25 |
| 本次复现 | 63.54 | 55.98 | **59.52** |

本复现精确率显著更高、召回率略低——这符合"解码期 top-k 截断"的预期：
截断提高精确率但牺牲召回。论文的召回率更高，可能因为其候选池构造
不同（RotoWire 完整 train split 的候选表更大，模型能选出更多三元组）。

> 注意：本地数据集由官方 valid split 顺序重划分而来（900/112/113），
> 样本量仅为论文的 1/5，**绝对数值不能直接与论文表格对齐**，
> 此处仅作为量级参照。

---

## 相关文件

| 文件 | 作用 |
|---|---|
| `src/skh/models/encoder.py` | 修复 1：双 mask 组合，改为 bool mask |
| `src/skh/models/planner.py` | 修复 2/3/4：分组感知解码、beam 修复、新增超参 |
| `src/skh/models/hunter.py` | 参数透传 |
| `scripts/tune_decode.py` | 验证集网格搜索解码超参 |
| `scripts/eval_final.py` | 细搜 + 测试集最终评测 |
| `scripts/diag_decode_budget.py` | 解码策略诊断对比 |
| `scripts/test_model.py` | 新增 encoder 数值稳定性自检 |
