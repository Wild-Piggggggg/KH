# 预训练语义初始化（Table P）

## 背景

论文 §IV-A 明确写 embedding "from randomly initialized states"，当前
`src/skh/models/embeddings.py` 的四路 `nn.Embedding` 就是照这个实现的，
因此 Table V / VI 的数字属于论文条件的复现。

本文档记录一条**扩展实验路线**：用预训练语言模型编码词表，作为
embedding 表的**初值**。

## 为什么不直接接一个预训练编码器

最直觉的做法是把 BERT/Sentence-Encoder 接进前向图。但这条路在这个项目里
代价很高：

- 序列长 626（三元组/样本），逐条送 BERT 的开销在训练里不可接受；
- 会改变模型结构，偏离论文设定，消融表的因果链就不干净了；
- `embeddings.py` 里已有 `ContextAwareEmbedding`（BERT 骨干，§IV-A-b），
  但从未启用——说明这条路在设计时就是留作对照的。

**实测的关键事实**：词表只有 1190 个 token。

| 通道 | 唯一 token |
|---|---|
| entity | 906 |
| attr | 61 |
| value | 1124（其中数值 147） |
| type | 22 |

四路 embedding 表最终只是查这张表（见 `data/collate.py` 的 `_pad_matrix`），
所以**离线一次性编码**就够了，运行时开销为零，模型结构完全不变。

## 三个关键设计决策

### 1. 数值不参与预训练初始化

实测 MiniLM 上：

| 对 | 相似度 |
|---|---|
| `26` ↔ `7` | 0.58 |
| `26` ↔ `0.462` | 0.31 |
| `26` ↔ `100` | 0.43 |

相似度反映的是**字符串长度**而非量级，纯属噪声。数值型属性值继续由
`NumericalTripleEmbedding` 的分桶通道处理（`bucket_emb`），预训练向量只
覆盖非数值 token。

覆盖率因此是分通道的：

| 通道 | 覆盖率 | 原因 |
|---|---|---|
| entity | 76.1% | 906 个实体名中大部分是非数值的（少数是"N/A"等） |
| attr | 5.1% | 61 个属性名 / 1190 词表 |
| value | 82.1% | 1124 个唯一值中 147 个是数值，被排除 |
| type | 1.8% | 22 个类型 / 1190 词表 |

> 注：覆盖率的分母是**全词表** 1190。四路表虽然共用词表 id，但各自查询的
> token 集合不同——entity 通道查实体名，attr 通道查属性名——所以每路需要
> 自己的表面形式映射。

### 2. 表面形式必须转成自然语言

预训练模型不认识 `Greivis_Vasquez` / `FG_PCT` / `TEAM-PTS_QTR_DIFF-FIRST`
这类符号化表面形式，直接编码得不到有用的语义。处理方式：

- 实体名：`Greivis_Vasquez` → `Greivis Vasquez`（下划线/连字符转空格）
- 属性名：查 `ATTRIBUTE_GLOSSARY`（61 个属性全部收录）
  `REB` → `rebounds`，`TEAM-PTS` → `team points`
- 属性类型：查 `TYPE_GLOSSARY`（`PLAYER` / `TEAM` / `NONE`）

### 3. 分通道 PCA（不白化）

**为什么分通道**：四路 embedding 表的参数彼此独立（虽然共用词表 id），
合并做 PCA 会让 token 数多的通道（entity 906、value 1124）主导主成分，
把 token 少的通道（attr 61、type 22）压扁。

**为什么不白化（重要）**

初版实现做了"逐维白化"（除以各维 std），理由是想让分布对齐 `N(0,1)`。
**这个做法是错的**，实测：

| 配置 | `REB`↔`OREB` 余弦 |
|---|---|
| PCA 60 维，未白化 | **0.621** |
| PCA 60 维，白化后 | **-0.017** |

白化后**所有**属性对的相似度都变成同一个值（-0.017），语义关系完全丢失。

机制：PCA 各维 std 相差可达 100 倍（attr 通道实测 0.289 → 0.003）。
逐维除以 std 会把**承载语义差异的低方差维度放大 3~4 倍**，反而淹没
高方差维度里的一致性信号。

**结论：语义保留远比尺度均匀重要。** 尺度失衡由后续可训练的
MLP / attention 层自行适应，而语义一旦被白化破坏就无法恢复。

最终实现只做**全局缩放**（整体 std 缩放到 1.0，对齐 `N(0,1)` 的量级），
保留 PCA 的方差结构。

`whiten_alpha` 参数保留了下来（0 = 不白化，默认；1 = 完全白化），
并在自检里固化成回归断言——**提醒后来者不要随手改成 1.0**。

**复制补维**：attr 通道只有 61 个 token、type 通道只有 22 个，而
`d_model=600`。PCA 最多给出 `min(N-1, H)` 个非退化成分，剩余维度没有
真实信息可填。

- 不补随机维：随机维在白化后会被拉成等方差纯噪声，稀释真实信号。
- 改为**等比复制**有效成分到 600 维（复制保持余弦相似度不变）。

实测（attr 通道，d_model=600，触发 10 倍复制）：

| 对 | 相似度 | 期望 |
|---|---|---|
| `REB` ↔ `OREB` | +0.621 | 相关 |
| `REB` ↔ `DREB` | +0.588 | 相关 |
| `PTS` ↔ `AST` | +0.207 | 相关 |
| `FG_PCT` ↔ `FT_PCT` | +0.524 | 应低 |
| `PTS` ↔ `MIN` | +0.081 | 应低 |
| `REB` ↔ `TEAM-NAME` | -0.037 | 应低 |

type 通道：`PLAYER` ↔ `TEAM` = +0.299（相关）。

## 可训练性

按用户选择：**仅作初始化**。embedding 表与 MLP 投影层都继续训练，
不是冻结参数。因此：

- 模型结构、参数量、运行时开销完全不变；
- checkpoint 的 `state_dict` 结构与 baseline 完全一致，
  `eval_final.py` / `tune_decode.py` 无需改动即可评测；
- 预训练信息只影响**优化初期的收敛路径**，不会限制模型最终的表达能力。

## 实现中踩过的坑（供后续维护参考）

### 坑 1：`run_ablation.py` 的 planner 路径覆盖

`run_ablation.py` 里有一段循环把四行强制设为纯三元组指针路径：

```python
for _key in ('plain', 'entity_aware', 'entity_aware_lg1', 'entity_aware_lg2'):
    ABLATIONS[_key].update(planner_mode='triple_only', max_steps=40)
```

新增 `pretrained` 行时若忘记加进去，该行会继承基础配置的
`planner_mode=constrained, max_steps=128`——**两行就不在同一路径上，
差异不能归因到预训练初始化**。实测该错误配置下 pretrained 行的 epoch 1
训练 loss 是 2.5736，而 baseline 是 5.0727，完全不是同一条曲线。

已把 `pretrained` 加入该列表。

### 坑 2：`--table all` 的语义

新增行到 `ABLATIONS` 后，`--table all` 会从 `list(ABLATIONS)` 取全部键，
导致历史 baseline 消融**多跑一组**、耗时与表格内容被静默改变。已改为
`all` 显式取 V + VI 两表，预训练行需 `--table P` 或 `--only pretrained`。

### 坑 3：缓存校验的"缺字段"语义

`whiten_alpha` 加入缓存 meta 后，早期版本的校验逻辑是
`if cached_alpha is not None and ...`，即**旧缓存缺该字段时会被误判为有效**，
从而静默使用未白化的向量。已改为"缺字段即失效"，并补了对应测试。

### 坑 4：PCA 白化破坏语义（最重要的一坑）

初版做了"逐维白化"，注释写"逐维标准差缩放到 1.0"但实现是全局 std。
修正为真正的白化后，实测发现**语义被破坏**：

| 配置 | `REB`↔`OREB` 余弦 |
|---|---|
| PCA 未白化 | 0.621 |
| PCA 白化 | **-0.017**（所有对都一样） |

机制：PCA 各维 std 相差 100 倍，逐维除以 std 把承载语义差异的低方差
维度放大 3~4 倍，淹没了高方差维度里的一致性信号。

最终改为**只做全局缩放**，不白化。`whiten_alpha` 参数保留但默认 0，
并在自检里固化成回归断言。

### 坑 5：复制补维的顺序

attr/type 通道样本数远小于 `d_model`，必须复制补维。**必须先白化再复制**
——若先复制再白化，复制把同一份信号重复 10 次，余弦相似度会整体坍缩。

（不过由于最终决定不白化，这个顺序问题在当前配置下不触发；保留说明以备
将来启用白化时参考。）

### 坑 6：`is_numeric_token` 的作用范围

数值排除只应作用于 **value 通道**。entity 通道里也可能有看起来像数字的
token（如 `"N/A"`），但那是球员名的占位值，不该被当成数值——所以
`channel_text()` 按通道分别决定，不是全局过滤。

## 编码器对比：mpnet vs Qwen3-Embedding-0.6B

### 背景

最初用的是 `sentence-transformers/all-mpnet-base-v2`（BERT 类，mean 池化，
768 维）。用户提出换成市面上更成熟的 embedding 模型，故接入
**Qwen3-Embedding-0.6B**（decoder-only，1024 维，MTEB Eng v2 均分 70.70，
高于 mpnet 的 ~69）。

模型已拉取到本地：`/home/pengzegao/models/Qwen3-Embedding-0.6B`（1.2 GB，
BF16）。环境统一用 `/home/pengzegao/anaconda3/envs/HW/bin/python`。

### 换模型必须同步改的两处

**1. 池化方式**：Qwen3 是 decoder-only 模型，官方推荐的句向量取法是
**last-token pooling**（取最后一个非 padding token 的隐状态），不是 mean。

且 tokenizer 必须设 `padding_side='left'`——否则"最后一个 token"取到的
是 padding 位置，句向量完全错乱，**且不会报错**，只会让语义静默变差。

实测三种池化在 6 个属性名上的表现（`REB↔OREB` 应高，`REB↔TEAM-NAME` 应低）：

| 池化 | REB↔OREB | REB↔TEAM-NAME | 相似度范围 |
|---|---:|---:|---|
| `last_token`（官方） | 0.717 | 0.661 | [0.454, 0.898] |
| `mean` | 0.791 | 0.816 | [0.619, 0.914] |
| `cls` | 0.067 | **1.000** | [0.052, 1.000] |

`cls` 直接崩掉（`REB` 与 `TEAM-NAME` 相似度 1.000），`mean` 更糟——
两个不同属性几乎重合。**只有 `last_token` 可用**。

代码里用 `ENCODER_SPECS` 表把「模型 → 池化 + padding_side」固化，
`resolve_encoder_spec()` 按模型名自动选，避免"换模型忘改池化"这类静默错误。

**2. 缓存校验**：池化方式错了句向量完全不同，必须进缓存校验项。
现在缓存带 **7 重校验**（见下）。

### 关键实测发现：Qwen3 的语义区分度显著弱于 mpnet

在 12 个 NBA 属性名上实测（`scripts/compare_embedders.py`）：

| 指标 | mpnet | Qwen3-0.6B |
|---|---:|---:|
| 与平均方向的平均余弦（各向异性） | 0.623 | **0.803** |
| 相关对平均余弦（REB↔OREB 等） | 0.665 | 0.701 |
| 无关对平均余弦（REB↔TEAM-NAME 等） | 0.434 | **0.675** |
| **区分度（相关 − 无关）** | **0.230** | **0.026** |

**Qwen3 的区分度比 mpnet 小 9 倍**。

原因是 Qwen3-Embedding 是 **instruction-tuned 检索模型**：它的训练目标是
"把 query 和相关文档拉近"，这会**主动压缩无关文本之间的距离**。而本项目
的用法是**对称的 token→token 语义比较**（词表里的 token 两两比语义），
既不是 query→document 检索，也不是非对称 STS 配对——恰好是这类模型最不擅长
的场景。

PCA 投影后的最终效果（`d_model=600`，含复制补维）：

| 编码器 | 相关对均值 | 无关对均值 | 区分度 |
|---|---:|---:|---:|
| mpnet | 0.472 | 0.189 | **0.283** |
| Qwen3 | 0.294 | 0.217 | 0.077 |

### 试过的补救手段（都无效，说明是模型固有属性）

| 手段 | Qwen3 区分度变化 | 结论 |
|---|---:|---|
| 基准（不处理） | 0.050 | — |
| `whiten_alpha` 0.25 / 0.5 / 0.75 / 1.0 | 0.051 / 0.052 / 0.053 / 0.050 | 白化只破坏语义，无效 |
| 去公共主方向 1 / 2 / 3 个 | 0.051 / 0.052 / 0.053 | 几乎无变化 |
| 中心化后归一化 | 0.048 | 无效（PCA 本身已中心化） |

**去公共主方向无效**的原因：PCA 的第一步就是中心化，与"去公共主方向"
在数学上几乎等价，所以增益接近 0。**白化无效**的原因与 mpnet 上一样：
逐维除以 std 会把承载语义差异的低方差维度放大，破坏语义结构。

结论：**这是模型固有属性，不是投影参数能修的**。相关对与无关对的区分度在
编码器输出阶段就已经被压扁了 9 倍，下游任何变换都无法凭空恢复。

保留 `n_remove_common` 参数（默认 0）是因为它对**其它**各向异性模型可能有用，
且开销极低，但**在 Qwen3 上实测无增益，不要指望它**。

### 指令前缀（instruction）为什么不用

Qwen3 官方支持给 query 侧加 `Instruct: {task}\nQuery: {text}` 前缀，
文档称检索场景能提升 1%~5%。

本项目默认**不加**（`pretrained_instruct: null`），理由：

1. 本项目是**对称**的 token→token 相似度，两侧加指令没有意义；
2. 两侧加**不同**指令会引入方向性偏置，而下游 PCA 依赖余弦相似度结构，
   偏置会污染主成分。

参数保留，将来做非对称任务（如"给属性名检索相关属性值"）时可直接启用。

### 缓存校验（7 重）

缓存路径：`data/rebuild_rotowire_fg_ablation_all_present/pretrained/<model_tag>_d<d_model>.npz`

| # | 校验项 | 为什么必须有 |
|---|---|---|
| 1 | 词表 SHA-256 | 词表变了，token id 全变 |
| 2 | `d_model` | 维度不匹配，embedding 表形状对不上 |
| 3 | 预训练模型名 | 换了模型向量完全不同 |
| 4 | `whiten_alpha` | 白化强度改变投影结果 |
| 5 | **`pooling`** | **池化错了句向量完全不同**（新增） |
| 6 | **`instruct`** | 指令变了向量也变了（新增） |
| 7 | **`n_remove_common`** | 公共主方向去除个数不同，投影结果不同（新增） |

> 早期版本的 `whiten_alpha` 校验逻辑有 bug：旧缓存缺该字段时会被误判为
> 有效。已修正为"缺字段即失效"，并补了对应测试。

### 用法

```bash
# 预计算（8~9 秒，GPU 0）
/home/pengzegao/anaconda3/envs/HW/bin/python -u scripts/precompute_pretrained_vectors.py \
    --model /home/pengzegao/models/Qwen3-Embedding-0.6B \
    --dtype bfloat16 --d-model 600

# 训练（配置见 configs/legacy/rotowire_qwen3_pretrained.yaml）
/home/pengzegao/anaconda3/envs/HW/bin/python -u scripts/train.py \
    --config configs/legacy/rotowire_qwen3_pretrained.yaml

# 编码器横向对比
/home/pengzegao/anaconda3/envs/HW/bin/python -u scripts/compare_embedders.py \
    --models /home/pengzegao/models/Qwen3-Embedding-0.6B \
             sentence-transformers/all-mpnet-base-v2
```

### 实现位置

| 文件 | 作用 |
|---|---|
| `src/skh/models/pretrained_vectors.py` | `ENCODER_SPECS` 规格表、`resolve_encoder_spec()`、`_last_token_pool()`、`remove_common_direction()` |
| `scripts/compare_embedders.py` | 编码器横向对比（原始空间 vs PCA 后） |
| `configs/legacy/rotowire_qwen3_pretrained.yaml` | Qwen3 单模型配置 |
| `scripts/run_ablation_v3_pretrained.py` | 三 arm（baseline / mpnet / qwen3）配对实验 |

#### 坑 7：SVD 成分符号任意 —— 破坏配对实验的可复现性（本次发现）

在核对"新代码路径 vs 旧 mpnet 缓存"是否一致时，发现**逐维数值差异极大**
（最大绝对差 28.8），但幅度完全相同、只有符号相反：

```
旧缓存 attr[10] = [-1.516, -2.097, -2.039, ..., 0.987, 0.794, 0.438]
新构建 attr[10] = [-1.516, -2.097, +2.039, ..., 0.987, -0.794, 0.438]
```

原因：**SVD 的奇异向量符号是任意的**。同一个子空间，成分向量可以整体翻转符号；
不同 LAPACK 版本 / 不同构建时间的进程可能给出相反的符号。

- **语义上无害**：这只是初值空间的一个正交变换，不改变向量的相对语义结构；
- **但会破坏配对实验的前提**：``run_ablation_v3_pretrained.py`` 的整个设计是
  "同 seed 下两个 arm 的模型随机初始化部分逐位相同，唯一差异是 embedding 初值"。
  如果初值本身每次构建都在变（哪怕只是符号翻转），这个前提就不成立。

**修法**：在 PCA 之后强制**每个成分在其绝对值最大的那个分量上为正**
（`components[np.arange(k), lead] > 0`），使投影与 LAPACK 的符号选择无关。

修完之后同一份数据在不同进程里构建出的向量**逐位相同**（已实测 3 个进程一致）。

> 这是**本次改动之前就存在的**问题（旧实现同样用 `np.linalg.svd`），
> 只是旧缓存与新构建的对比把它暴露了出来。因为预训练初始化是**旁路**，
> 历史实验的结论不受影响；但**后续所有配对实验都会受益**。

## 实现位置（旧）

| 文件 | 作用 |
|---|---|
| `src/skh/models/pretrained_vectors.py` | 表面形式归一化、离线编码、PCA+白化、缓存 |
| `scripts/precompute_pretrained_vectors.py` | 离线预计算并缓存成 npz |
| `src/skh/models/embeddings.py` | `NumericalTripleEmbedding(pretrained_init=...)` + `apply_pretrained_init()` |
| `src/skh/models/hunter.py` | `StructuredKnowledgeHunter(pretrained_init=...)` 透传 |
| `scripts/train.py` | `--pretrained-emb` / `--pretrained-model` / `--pretrained-rebuild` |
| `configs/legacy/rotowire_pretrained.yaml` | 与 baseline 逐项相同，仅差 `pretrained_emb: true` |
| `scripts/test_pretrained_vectors.py` | 68 项自检 |

## 缓存与复现

缓存路径：`data/local/pretrained/<model_tag>_d<d_model>.npz`

缓存带 4 重校验，任意一项不符即失效并重建：

1. 词表 SHA-256
2. `d_model`
3. 预训练模型名
4. `whiten_alpha`

> 早期版本的 `whiten_alpha` 校验逻辑有 bug：旧缓存缺该字段时会被误判为
> 有效。已修正为"缺字段即失效"，并补了对应测试。

> **注**：本节描述的是 mpnet 时代（4 重校验）的实现。引入 Qwen3 后扩展到
> **7 重**（新增 pooling / instruct / n_remove_common），见上文
> 「编码器对比」小节。
## 结果

> **注意**：本节记录的是基于**旧小数据集** `data/local`（900/112/113）的
> 实验。后续在自行抓取重建的大数据集
> `data/rebuild_rotowire_fg_ablation_all_present`（5162/1125/1119）上的
> 双 arm 配对实验见 [`PRETRAINED_EMB_V3.md`](PRETRAINED_EMB_V3.md)。
>
> 两次实验的结论**不能直接互相印证**，因为未���实体比例差异巨大
> （小数据集 12.9%，大数据集 0.0%）。

实验：`results/ablation_pretrained_20261202/`（已归档至
`results/_archive/`），30 epochs，seed=42，GPU 1。
两行**唯一差异**是 `pretrained_emb`（`planner_mode=triple_only`、
`max_steps=40`、解码预算、损失权重、随机种子全部相同，由
`scripts/test_ablation_configs.py` 机器校验）。

| 配置 | GPU | 状态 | Epoch | P% | R% | F1% | Entity F1% |
|---|---:|---|---:|---:|---:|---:|---:|
| + Entity-Aware + 1 LG fusion（随机初始化） | 1 | completed | 4 | 70.15 | 61.81 | 65.72 | 77.33 |
| **+ Pretrained Semantic Init** | 1 | completed | 4 | **71.24** | **62.77** | **66.74** | **77.84** |

差值：**CS F1 +1.02 pp**（CS-macro F1 +0.88、Entity F1 +0.51、验证 F1 +0.96）。

### 显著性：方向一致但单 seed 不显著

逐 epoch 比较验证 F1（30 个 epoch）：

| 统计量 | 值 |
|---|---|
| pretrained 更高的 epoch | 20 / 30 |
| baseline 更高的 epoch | 10 / 30 |
| 平均差 | +0.44 pp（标准差 0.89） |
| 符号检验 p 值 | **0.0987** |

只看 epoch ≥ 4：18/27 个 epoch 更高，p = 0.1221。

**结论**：预训练初始化在 2/3 的 epoch 上带来一致的提升，最终测试 F1 也更高
（+1.02 pp），但**单 seed 的符号检验未达到 0.05 显著性**。这个量级的差异
与项目已知的单 seed 方差相当（对照历史消融表 `entity_aware_lg1` = 66.05
vs 本次重跑 65.72，差 0.33 pp）。

要下结论需要**多 seed 重复**（每个 seed 一次完整训练）。结论应表述为
"预训练语义初始化是一个**小幅、方向一致但尚未确证**的增益"，而不是
"确认有效"。

### 收敛速度

预训练初始化**没有**明显加快早期收敛：

| epoch | baseline 验证 F1 | pretrained 验证 F1 | Δ |
|---:|---:|---:|---:|
| 1 | 52.73 | 52.26 | -0.47 |
| 2 | 50.52 | 51.17 | +0.66 |
| 3 | 55.70 | 56.09 | +0.39 |
| 4 | 59.87 | 60.83 | +0.96 |

epoch 1 基本持平（训练 loss 5.0727 vs 5.0238）。这符合预期：embedding 表
在训练中会被完全重塑，预训练只提供了一个略有偏好的起点。

## 预期收益与局限

**可能有效的地方**

- 18.0% 的测试实体在训练集从未出现（9156/70738 条三元组涉及未见实体），
  随机初始化对这些 token 没有任何泛化能力。实测预训练向量对未见实体的
  最近邻相似度 0.335（低于已见实体的 0.458），说明它们确实落在了一个
  不同的、更"疏"的区域——有区分力，不是退化成噪声。
- 收敛速度：属性名之间的语义关系（`REB`/`OREB`/`DREB`）不需要从头学。

**可能无效的地方**

属性选择的 GT 偏好高度"结构性"，而非语义性：

| 属性 | GT 选择率 |
|---|---|
| TEAM-NAME | 0.929 |
| TEAM-CITY | 0.896 |
| TEAM-PTS | 0.819 |
| PLAYER_NAME | 0.248 |
| FG_PCT | 0.001 |
| OREB | 0.001 |
| START_POSITION | 0.000 |

区分靠的是"这是哪个属性"和"数值量级"，而不是"语义相近"。这恰好解释了
为什么 `START_POSITION`、`FT_PCT` 这类语义上高度混淆的属性选择率近乎为零
——语义相近并不能带来区分力。**预训练语义模型大概率帮不上主要的增益点**，
实测 +1.02 pp 也印证了这一点：这个量级远小于 Table V 里
"Plain → Entity-Aware"带来的 +7.96 pp。

## 与论文的关系

论文 §IV-A 规定随机初始化，因此 Table P **不是论文条件的复现**，而是扩展
对照。原有 Table V / VI 的 baseline 行完全保留，未做任何改动。

`run_ablation.py --table all` 仍然只跑原来的 6 组（V + VI），预训练行需要
显式 `--table P` 或 `--only pretrained`。
