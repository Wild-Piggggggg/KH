> 历史记录：pretrained-v3 结果已清理，数值仅供背景参照。

# v3 消融 + 预训练语义初始化（双 arm 配对实验）

## 背景

`results/ablation_v3_20261125/` 是目前最完整的一组消融（A1–A7，逐步叠加组件）：

| ID | 配置 | planner 路径 | v3 测试 CSF1% |
|---|---|---|---:|
| A1 | Global（Plain Transformer） | `triple_only` | 54.97 |
| A2 | Local + Global（L+G 直接相加） | `triple_only` | 54.58 |
| A3 | + 1 LG Fusion | `triple_only` | 54.23 |
| A4 | + 2 LG Fusion（仅 Triple） | `triple_only` | 54.95 |
| A5 | + Entity State Only（无实体预测） | `entity_state_only` | 55.83 |
| A6 | + Entity Prediction / Entity Loss | `entity_joint` | 55.78 |
| A7 | + Matching Loss（完整 Hunter） | `entity_joint` | 54.41 |

数据用的是 `data/rebuild_rotowire_fg_ablation_all_present`
（train 5162 / valid 1125 / test 1119，vocab 1246），比早期的 `data/local`
（900/112/113，vocab 1190）完整得多。

> **这是本项目现在的默认数据集。** v3 的七组基线配置已备份到
> `configs/ablation/v3/<key>.yaml`——脚本从这里读配置，不再依赖
> `results/` 下的历史目录（那些目录可能被清理，但配置是复现实验的前提）。

本实验把这 7 组配置**逐项照搬**，只把 embedding 表的初值从
`nn.Embedding` 默认的 N(0,1) 随机初始化换成预训练语义向量。

**模型结构、参数量、运行时开销完全不变**——预训练向量只是初值，表本身
仍然参与训练（不是冻结参数），`state_dict` 结构也与 baseline 完全一致。

---

## 为什么必须跑两个 arm

之前那次对照（`results/ablation_pretrained_20261202/`）只跑了 `pretrained`
一组，拿它跟历史 baseline 比。这在统计上有缺陷：

- 两组虽然 seed 相同，但**运行时机不同**——代码已改过、数据加载路径不同、
  GPU 状态不同。任何与 seed 之外的偶然因素都会混进差值里；
- 单 seed 的符号检验 p=0.0987 未达显著，与项目已知方差（0.33 pp）同量级。

所以本实验采用**配对设计**：同一个 seed 下 `baseline` 与 `pretrained`
各跑一次，差值

\[
\Delta(\text{seed}) = \text{pretrained}(\text{seed}) - \text{baseline}(\text{seed})
\]

消掉了 seed 主效应与大部分环境噪声。

---

## 随机性纯净性（已实测）

`scripts/train.py` 的执行顺序是：

```
set_seed(cfg.seed)          ← 第 262 行
  ↓
load_split(...)              ← 数据加载
  ↓
build_vocab / compute_value_buckets
  ↓
[pretrained 分支]            ← 离线编码 + PCA，纯 numpy 计算
  ↓
StructuredKnowledgeHunter(...)  ← 建模，消耗 torch RNG
```

预训练分支位于 `set_seed` 与建模之间，**必须确认它不消耗随机数**，否则
启用预训练会改变模型的随机初始化，两个 arm 就不可比。

已实测验证：启用/禁用预训练两种情况下，模型的 **146 项 `state_dict`
张量逐位相同**，后续 torch / numpy / python 三个 RNG 状态也完全一致。

结论：同一 seed 下两个 arm 的模型随机初始化部分**完全相同**，Δ 可以干净
地归因到 embedding 初值这一个变量。

> 附带一个细节：预训练分支里 `pca_project` 有 `seed` 参数，但当前实现
> 不用它（PCA 无随机性）；补维用的是等比复制而非随机维。所以不消耗 RNG。

---

## 预训练向量是怎么来的

| 环节 | 做法 |
|---|---|
| 预训练模型 | `sentence-transformers/all-mpnet-base-v2`（hidden 768） |
| 表面形式 | `Greivis_Vasquez`→`Greivis Vasquez`；`FG_PCT`→`field goal percentage`（61 个属性全收录于 `ATTRIBUTE_GLOSSARY`） |
| 数值处理 | **不参与**预训练初始化（继续走分桶通道）——相似度反映字符串长度而非量级，是噪声 |
| 投影 | **分通道** PCA 到 d_model=600（大通道不主导主成分），不白化，只做全局缩放到 std 1.0 对齐 N(0,1) |
| 补维 | attr/type 通道 token 数远小于 600，用**等比复制**（保持余弦不变），不补随机维 |
| 缓存 | `data/rebuild_rotowire_fg_ablation_all_present/pretrained/all-mpnet-base-v2_d600.npz` |

覆盖率（分母为全词表 1246）：entity 76.6% / attr 4.9% / value 82.4% / type 1.8%。

缓存带 4 重校验（词表 SHA-256 / d_model / 模型名 / whiten_alpha），任一不符即失效重建。

**为什么不直接把 BERT 接进前向图**：序列长 626，训练开销不可接受；会改变
模型结构，使消融的因果链不干净；而且 `embeddings.py` 里的
`ContextAwareEmbedding`（BERT 骨干，§IV-A-b）从未启用——这条路在设计时
就是留作对照的。词表只有 1246 个 token，离线一次编码就够，运行时开销为零。

**为什么不白化**：实测 PCA 各维 std 相差可达 100 倍，逐维除以 std 会把
承载语义差异的低方差维度放大 3–4 倍，attr 通道 `REB`↔`OREB` 的余弦相似度
从 **0.621 塌缩到 -0.017**（所有相似度变成同一个值，语义完全丢失）。
语义保留远比尺度均匀重要。

详见 `PRETRAINED_EMB.md`。

---

## 配置继承方式

**不重新拼装配置**，而是直接读取 `configs/ablation/v3/<key>.yaml`
（从 `results/ablation_v3_20261125/<key>/config.yaml` 备份而来），只改：

- `output_dir`
- `seed`（多 seed 时）
- `pretrained_emb` 及其配套参数（`pretrained_model` / `pretrained_pooling` /
  `pretrained_whiten_alpha`）

这样连 `triples_per_entity: null` 这类细节都不会走样。已用脚本校验：
**7 组相对 v3 的差异集合严格等于 `{pretrained_emb, pretrained_model,
pretrained_pooling, pretrained_whiten_alpha}`**，其余逐项一致。

每次训练的 `status.json` 里都记录了 `config_diff_vs_v3`，便于事后审计。

---

## 运行方式

```bash
cd /home/pengzegao/KH2/KH

# 单 seed 双 arm × 7 组 = 14 次训练（7 卡并行约 160 分钟）
python scripts/run_ablation_v3_pretrained.py --gpus 0 1 2 3 4 5 6

# 多 seed 显著性验证：3 seed × 7 组 × 2 arm = 42 次训练
#   7 卡并行约 8 小时（3 轮）
python scripts/run_ablation_v3_pretrained.py --gpus 0 1 2 3 4 5 6 \
    --seeds 42 43 44

# 只跑关键组，先看方向
python scripts/run_ablation_v3_pretrained.py --gpus 0 1 \
    --only plus_matching plain --seeds 42 43 44

# 只汇总已有结果（可重复执行）
python scripts/run_ablation_v3_pretrained.py --collect-only \
    --output-root results/ablation_v3_pretrained_20261203
```

### 产物

| 文件 | 内容 |
|---|---|
| `tables.md` | 配对统计表 + 逐次运行明细 |
| `comparison.csv` | 逐次运行（UTF-8-BOM，含 arm / seed 列） |
| `paired_deltas.csv` | 逐 seed 配对差值 |
| `paired_stats.json` | 每组的统计量 |
| `summary.json` | 所有 run 的状态与指标 |
| `manifest.json` | 配置、源码与输入 SHA-256 哈希 |
| `<key>__<arm>__s<seed>/` | 单次训练的完整目录 |

---

## 统计方法

### 「配对」与 n 的含义

比较的单位**不是**单次训练，而是**同 seed 下两次训练之差**：

\[
\Delta(\text{seed}) = \text{pretrained}(\text{seed}) - \text{baseline}(\text{seed})
\]

一个 seed 贡献**一个**配对。配对数 `n` 有两个层次，表格里分别体现：

| 层次 | n 的含义 | 3-seed 设计下的最终值 |
|---|---|---:|
| 每组内 | 该组的配对数 = 跑完的 seed 数 | 3 |
| 跨组汇总 | 全部组的配对数之和 | 21 |

**注意**：`n=1` 指的是「只有一个 seed 的 baseline/pretrained 都跑完」。即使三个
baseline 都跑完，只要对应的 pretrained 还在跑，该组的 n 仍是 1。

### 各统计量的适用门槛

| 方法 | 门槛 | 说明 |
|---|---|---|
| 符号检验（精确二项） | 无下限，但 n<3 无信息量 | 分布无关的主检验 |
| Wilcoxon 符号秩检验 | n≥5 | 利用差值大小信息 |
| 配对 t 检验 | n≥3 | 参考用，对离群值敏感 |
| bootstrap 95% CI | n≥2 才有意义 | 给出效应量的不确定区间 |

符号检验在各 n 下能达到的最小 p（全部同向时）：

| n | 最小 p | 说明 |
|---:|---:|---|
| 1 | 1.00 | 无信息 |
| 3 | 0.25 | 不可能显著 |
| 5 | 0.0625 | 刚好可能 |
| 6 | 0.031 | 可以显著 |
| 21 | < 0.001 | 充足功效 |

**这是 3 个 seed 不算多的原因**：配对设计下符号检验要 6 对才能到 p<0.05。
所以本实验的判定依据主要是 **bootstrap 95% CI 是否包含 0** + **各组方向是否
一致**，而不是指望符号检验打出显著。

若各组方向混杂，跨组汇总的均值会互相抵消——那本身就是「没有稳定效应」
的证据，不应把汇总当作更强的结论。

对每组的 seed 配对差值集合 \(\{\Delta(\text{seed})\}\)：

| 方法 | 用途 |
|---|---|
| 符号检验（精确二项） | 分布无关的主检验，样本少时也稳健 |
| Wilcoxon 符号秩检验 | 利用差值大小信息，n≥5 时启用 |
| 配对 t 检验 | 参考用，对离群值敏感 |
| bootstrap 95% CI | 给出效应量的不确定区间（10000 次重采样） |

同时报告 Δ 的均值、标准差、胜/负计数。

**判定标准**：只有当符号检验 p < 0.05 **且** bootstrap 95% CI 不包含 0，
才认为效应成立。否则表述为「方向一致但尚未确证」。

---

## 重要前提：v3 数据集上「未见实体泛化」这个动机基本不成立

预训练初始化最直接的动机是「训练集没见过的实体，随机初始化完全没有泛化
能力」。但这个前提在两个数据集上差别巨大：

| 数据集 | train 样本 | train 实体数 | test 三元组 | 未见实体三元组 | 占比 |
|---|---:|---:|---:|---:|---:|
| `data/local`（官方 valid 重划分） | 900 | 802 | 70,738 | 9,156 | **12.9%** |
| `data/rebuild_rotowire_fg_ablation_all_present`（官方划分） | 5,162 | 943 | 700,494 | 21 | **0.0%** |

原因很清楚：`all_present` 用了**官方 train/valid/test 划分**，同一赛季内
的同一批球员、球队在三份数据里高度重叠。943 个训练实体已经覆盖了测试集
里几乎所有实体（测试集只有 1 个实体、21 条三元组是全新的）。

其余通道同理：

| 通道 | train 独有 token | test 独有 token |
|---|---:|---:|
| attr | 61 | 0 |
| value | 1,167 | 2 |

**含义**：

1. 预训练初始化在 v3 上**不再有「泛化到未见实体」这个主要卖点**——它能
   改善的主要是**已见实体之间的语义相似度结构**（比如 `REB`/`OREB`/`DREB`
   的初始相对位置），而不是「让没见过的人变得可表示」。
2. 之前在 `data/local` 上测到的 +1.02 pp，**其中「未见实体泛化」的贡献
   占比可能不低**，而这个贡献在 v3 数据集上被数据划分本身消掉了。
3. 因此在 v3 上重跑，**预期效应量会比 local 上更小**。这是数据划分的
   性质决定的，不是实现问题。

这不意味着实验没价值——它换了一个更干净的检验场景：**在实体几乎完全
见过的条件下，预训练语义结构是否还有独立贡献**。但结论的适用范围要
写清楚，不能把 v3 上的数字直接拿去解释 local 上的现象。

---

## 预期与局限

**可能有效的地方**

- 已见实体之间的语义关系（`REB`/`OREB`/`DREB`）不需要从头学；attr 通道
  61 个属性全部被预训练向量覆盖（虽然只占全词表 4.9%，但 attr 通道
  实际查询的就是这 61 个 token）。
- 收敛速度：embedding 表在训练中会被完全重塑，预训练只提供一个略有
  偏好的起点——预期**不会**明显加快早期收敛。

**可能无效的地方**

属性选择的 GT 偏好高度「结构性」而非「语义性」（local 数据集上的统计）：

| 属性 | GT 选择率 |
|---|---:|
| TEAM-NAME | 0.929 |
| TEAM-CITY | 0.896 |
| TEAM-PTS | 0.819 |
| PLAYER_NAME | 0.248 |
| FG_PCT | 0.001 |
| OREB | 0.001 |
| START_POSITION | 0.000 |

区分靠的是「这是哪个属性」和「数值量级」，不是「语义相近」。这恰好解释了
为什么 `START_POSITION`、`FT_PCT` 这类语义上高度混淆的属性选择率近乎为零。
**预训练语义大概率帮不上主要的增益点**——之前在 local 数据集上的
+1.02 pp（远小于「Plain → Entity-Aware」的 +7.96 pp）印证了这一点。

---

## 与论文的关系

论文 §IV-A 规定 embedding "from randomly initialized states"，因此本实验是
**扩展对照**，不是论文条件的复现。原 v3 的 A1–A7 数字完全保留、未做任何改动。

---

## 第一次运行的结果（已停止，10/42 完成）

首轮设计是「30 epoch 到顶，best-epoch 选优」，3 seed × 7 组 × 2 arm。
跑完 seed 42 的前 4 组（10 个任务）后停止——不是因为结果不好，而是因为
**逐 epoch 曲线暴露了一个设计问题**（见下）。

### 最终 F1：没有提升

| 组 | baseline F1% | pretrained F1% | Δ |
|---|---:|---:|---:|
| A1 plain | 55.27 | 54.16 | -1.11 |
| A2 entity_aware | 54.16 | 54.51 | +0.35 |
| A3 lg1 | 54.63 | 53.00 | -1.63 |
| A4 lg2 | 54.02 | 55.53 | +1.51 |

**Δ均值 -0.22 pp，2 胜 2 负**——完全落在单 seed 的噪声里（A3/A4 与 A1/A2
是同一量级的随机波动）。

### 逐 epoch 曲线：优势在早期，随后被抹平

这才是关键发现。A1 (plain) 的验证 CS F1 对比：

| epoch | baseline | pretrained | Δ |
|---:|---:|---:|---:|
| 1 | 41.39 | 42.17 | **+0.78** |
| 2 | 42.47 | 44.22 | **+1.75** |
| 3 | 42.68 | 43.39 | **+0.71** |
| 5 | 46.13 | 43.93 | -2.20 |
| 10 | 49.74 | 50.95 | +1.21 |
| 15 | 52.33 | 50.11 | -2.22 |
| 20 | 53.29 | 52.86 | -0.43 |
| 30 | 53.39 | 53.15 | -0.24 |

pretrained 更高的 epoch 只有 **12/30**。其他三组同样呈现「起跑快、终点平」：

| 组 | pretrained 更高的 epoch | 最佳 epoch（base / pre） |
|---|---:|---|
| A1 plain | 12/30 | 17 / 19 |
| A2 entity_aware | 4/30 | 26 / 8 |
| A3 lg1 | 17/30 | 17 / 18 |
| A4 lg2 | 15/30 | 17 / 12 |

**机制解读**：预训练语义初始化提供了一个更好的起点，**早期收敛更快**
（ep1-3 明显领先），但这个优势随着训练推进被数据本身抹平；到 best-epoch
选取时，两臂的差距已经在噪声内。

### 这暴露了首轮设计的问题

首轮问的问题是「**最终**哪个更好」。但如果预训练的作用机制是「加快收敛」，
那这个问题**测不到它擅长的东西**——30 epoch 训到收敛，early advantage
必然被抹平。要测「加快收敛」，就该在**收敛之前**停下来比较。

这不是 p-hacking 的找借口，而是：机制假设（预训练提供语义先验 → 更快
收敛）应该用能暴露该机制的设计来检验。首轮设计实际上在检验一个不同的
假设（「预训练带来更好的最终解」），而那个假设的预期效应量本来就很小
（参照：local 上也只有 +1.02 pp，而「Plain → Entity-Aware」是 +7.96 pp）。

### 一个需要排除的干扰：A2 两臂曲线几乎重合

A2 (entity_aware) 两臂的验证 F1 逐 epoch 几乎重合（loss 平均绝对差
0.021），一度让人怀疑初始化没生效。**排查后确认是巧合**：

| 检查项 | 结果 |
|---|---|
| 两臂配置差异 | 仅 `pretrained_emb`（false/true） |
| 预训练向量覆盖率 | 两臂一致（entity 76.6% / value 82.4% / attr 4.9% / type 1.8%） |
| 训练后 embedding 权重 | **0% 相同行**——初值生效且被梯度更新 |
| 四组 loss 差异量级 | 0.019 / 0.021 / 0.019 / 0.025——A2 并无异常 |

### 保留下来的结果

`results/ablation_v3_pretrained_20261203/` 保留（10 个已完成任务 + 被中断
任务的日志）。新设计的实验会复用其中的 30 epoch 结果作为「长程」对照，
不必重跑。

### 补充分析：逐 epoch 差值的完整分解

首轮停止后，对已有的 30 epoch 曲线做了分段分解（4 组 × 30 epoch = 120 个
配对 epoch）。**这个分析推翻了"预训练加快收敛"的初步解读**：

| epoch 区间 | 平均 Δ(val F1) | pretrained 更优占比 |
|---|---:|---:|
| 1–3 | -0.42 | 4/12 (33%) |
| 4–5 | -0.39 | 4/8 (50%) |
| 6–10 | -0.54 | 5/20 (25%) |
| 11–15 | +0.20 | 10/20 (50%) |
| 16–20 | -0.37 | 8/20 (40%) |
| 21–30 | -0.20 | 17/40 (42%) |
| **全部** | **-0.25** | **48/120 (40%)** |

符号检验（双侧精确二项）：K=10 时 p=0.0385、K=30 时 p=0.0353——**但方向
是 pretrained 更少**。也就是说：

- **不存在稳定的"早期收敛优势"**。A1 在 ep1-3 是 3/3 全胜，但 K=5 就回落到
  3/5、K=10 只有 4/10（勉强过半）。单看某一组的前 3 个 epoch 会误判。
- 唯一**统计上可辨认**的效应是 pretrained **系统性略差**（120 个 epoch 里
  48 次更优，p≈0.035）。这与最终 F1 的 Δ 均值为负一致。
- 效应量极小（-0.25 pp），且这是 4 组共享同一 seed 42 的数据——组间不独立，
  p 值偏乐观，不能当作定论。

### 修正后的判断

原设计的 30-epoch-to-best-epoch 协议**测不到预训练可能有的任何优势**，
但现有数据也不支持"预训练加快收敛"这个假设。若要继续做这个实验，需要先
明确要检验的机制，再据此选协议——而不是先跑完再挑指标。

---

## 与论文的关系

论文 §IV-A 规定 embedding "from randomly initialized states"，因此本实验是
**扩展对照**，不是论文条件的复现。原 v3 的 A1–A7 数字完全保留、未做任何改动。

---

## 实现位置

| 文件 | 作用 |
|---|---|
| `scripts/run_ablation_v3_pretrained.py` | 双 arm × 多 seed 的运行与统计脚本 |
| `src/skh/models/pretrained_vectors.py` | 表面形式归一化、离线编码、PCA 投影、缓存 |
| `src/skh/models/embeddings.py` | `apply_pretrained_init()`——覆盖 embedding 表对应行 |
| `src/skh/models/hunter.py` | `pretrained_init` 透传 |
| `scripts/train.py` | `--pretrained-emb` 等开关 |
| `scripts/precompute_pretrained_vectors.py` | 离线预计算缓存 |
| `scripts/test_pretrained_vectors.py` | 33 项自检 |
