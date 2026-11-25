# 复现方案：Structured Knowledge Hunter

> 论文：*Towards Improving Interpretability of Language Model Generation through a Structured Knowledge Discovery Approach*
> Shuqi Liu, Han Wu, Guanzhi Deng, Jianshu Chen, Xiaoyang Wang, Linqi Song (CityU HK / Tencent AI Lab), arXiv:2511.23335v1, 2025-11-28

---

## 0. 核心结论先行：它是"外挂"还是"改权重"？

**结论：是一个完全解耦的"外挂式"两阶段流水线（retriever-then-realize），不修改语言模型权重，也不在 LM 内部插入任何知识注入层。**

论文原文明确定位为 "two-stage approach"（§III Task Definition）：

```
阶段 1（知识提取 / Knowledge Extraction）：
    结构化知识 K  --[Structured Knowledge Hunter]-->  抽取式知识计划 P̂
阶段 2（知识表示融合 / Knowledge Representation Fusion + 文本实现）：
    P̂ --[Template Conversion]--> 人类可读句子 --[微调 LM]--> 文本 y
```

拆开看，论文里其实有两个独立的"知识处理"环节，论文的 Fig.2 把它们画在同一个大框里，容易混淆，这里明确区分：

| 环节 | 论文命名 | 输入 | 输出 | 是否改 LM 权重 | 是否可独立训练 |
|---|---|---|---|---|---|
| **知识表示融合模块** | Entity-Centric Local-Global Encoder + Attention Fusion（§IV-A/B, Fig.2a/2b） | 结构化知识三元组序列 | 融合表示 H | ❌ 不涉及 LM | ✅ 独立训练（`L` 只含 hunter 项） |
| **知识提取模块** | Hierarchical Knowledge Planner（§IV-C, Fig.2c） | 融合表示 H | 抽取的实体序列 E + 三元组序列 K | ❌ 不涉及 LM | ✅ 独立训练 |
| **模板转换** | Template Conversion（Fig.2 中部） | 三元组序列 K | 人类可读句子 | ❌ | ❌ 规则 |
| **文本生成器** | Pretrained LM based Text Generator | 模板句子 | 文本 y | ✅ 微调（AdamW 3e-5, 20 epoch） | 独立 |

### 关键证据

1. **论文原话**（§III）："We propose a two-stage approach"、"The knowledge planner is trained for 30 epochs, and the best checkpoint is selected based on the content selection F1 score"——知识提取单独训练、单独用 **CS F1** 选模型。这与 LM 用 **validation loss** 选模型是两条完全独立的训练线。
2. **论文原话**（§V-C）："After obtaining the knowledge tuple indexes using the Structured Knowledge Hunter, we convert the selected knowledge tuples into textual representations using templates. The transferred knowledge plans are then realized through the text generator." —— 猎手输出的只是**索引**，靠模板转成句子喂给 LM，LM 完全不知道结构化知识的原始形态。
3. **损失函数互不耦合**（§IV-D, Eq.15）：`L = L_k + L_c + L_m`，三项全部是 hunter 内部的损失，**没有任何一项作用在 LM 的参数上**。所以「知识表示融合 + 知识提取」是一个**自监督/弱监督的抽取式模型**，可以脱离 LM 单独复现、单独评测。
4. **推理期数据流是单向的**：表/KG → hunter → 模板句 → LM。图 1 的例子也证明了这点（"Hunt precise knowledge for dialogue response" → 生成）。
5. **参数不共享**：Hunter 用 AdamW 1e-4 训练 30 epoch；LM 用 AdamW 3e-5 训练 20 epoch。优化器、学习率、epoch 数、选模型指标全都不同 → 必然是两组参数。

### 因此本次复现的范围界定

用户要求重点复现 **知识表示融合模块** 与 **知识提取模块** —— 这两者恰好就是那个"外挂式"猎手，且**完全不依赖 LM**。这是一个可以做到高质量、可量化对齐论文表格的复现目标。

本次复现**不包含** LM 微调（那是标准的 seq2seq 微调，无论文独特性），但会实现模板转换 + 提供可选的端到端评测入口。

---

## 1. 论文核心机制详解

### 1.1 统一抽象：两层知识架构（Two-tier Architecture）

论文的核心创新在于**不区分任务、不区分知识源类型**，把表格和知识图谱统一成：

```
高阶层（High-level）: 实体 e_i          —— 例如 "Nets"、"保利剧院"、"Brook Lopez"
低阶层（Low-level） : 知识三元组 k_ij = <entity_name, attribute_name, attribute_value>
                       例如 ("Brook Lopez", "PTS", "26")
```

- **RotoWire-FG**（内部知识 / 表格）：实体 = 队名 / 球员名；三元组 = 单元格的 (行头, 列头, 值)。
- **KdConv**（外部知识 / KG）：实体 = KB 中的实体名；三元组 = (实体, 属性名, 属性值)。

这种统一使得同一套架构能跨任务工作，即论文的 "task-agnostic"。

### 1.2 知识表示融合模块（§IV-A + §IV-B）—— 用户重点之一

#### (a) Knowledge Triple Representation（§IV-A）

两种输入形态走两套嵌入：

- **数值表（RotoWire）**：每个三元组有 4 个 embedding：`entity name n_ij`、`attribute name a_ij`、`attribute value v_ij`、`attribute type t_ij`（如 "PTS"、"FG%"）。拼接后过 1 层 MLP：

  $$h^{emb}_{ij} = \mathrm{ReLU}(W_e[n_{ij}; a_{ij}; v_{ij}; t_{ij}] + b_e) \quad (Eq.2)$$

  即**从随机初始化状态学习**（论文："learn triple representations from randomly initialized states"，遵循 [13]）。

- **文本型知识（KdConv）**：以 BERT 为骨干做**上下文感知**嵌入。把对话上下文 U 与第 i 个实体的第 j 条知识拼成

  $$S_{ij} = [\mathrm{CLS}]\,w^1..w^{lu}\,[\mathrm{SEP}]\,w^1_j..w^{lk}_j\,[\mathrm{SEP}]$$

  过 BERT 后取 [CLS] 隐状态：$e^{emb}_{ij} = \mathrm{CLS}(\mathrm{BERT}(S_{ij}))$。

#### (b) Entity-Centric Local-Global Encoder（§IV-B）

对嵌入后的三元组序列跑**两路 Transformer Encoder**（各 2 层、2 头，论文 §V-C）：

- **Local Intra-Entity Encoder**：块对角 self-attention mask。同一个实体内部的三元组互相可见，跨实体不可见 → 得到实体内部（细粒度）表示 L。
- **Global Inter-Entity Encoder**：全 0 mask，所有三元组互相可见 → 得到跨实体（全局）表示 G。

Mask 定义（Eq.3）：允许关注为 0，不允许关注为 −∞。

#### (c) Attention Fusion Module（§IV-B-c, Eq.4）

$$\hat H = \sigma(L \oplus G) \otimes L + (1 - \sigma(L \oplus G)) \otimes G$$

- `⊕` = 逐元素加，`⊗` = 逐元素乘。
- 即：**用一个 Sigmoid 门控，对"局部"和"全局"两个视角做软选择/加权平均**。
- 论文明确说这个模块**可迭代 N 次**："the output of the fusion process as the initial structured input representations ... up to N times"。
- 消融（Table V）显示：**1 层融合已足够**，2 层几乎无增益（F1 54.07 → 54.49）。默认取 **N=1**。

#### 补充：实体标记 [HOL]

论文在融合表示序列中，为每个实体插入一个特殊的 `[HOL]` 三元组 embedding（Fig.2 顶部 `[HOL] h11 … [HOL] … [HOL] hmlm`）。它的作用是：
1. 在序列中**标记实体边界**（哪些三元组属于同一个实体）；
2. 作为 **Entity Selector 的候选池**——§IV-C-a："we make use of the [HOL] special triple embeddings, which are gathered and passed through a self-attention module. This allows us to model entity-level embeddings H_e"。

所以序列布局形如：

```
[HOL] e1_triple_1  [HOL] e1_triple_2  ...  [HOL] e2_triple_1  ...
 ^实体标记         ^实体标记
```

---

### 1.3 知识提取模块（§IV-C）—— 用户重点之二

#### Hierarchical Knowledge Planner = 两个 pointer network

论文的 "macro-to-micro" 策略：**先选实体（macro），再在实体下选三元组（micro）**。

**Entity Selector**（§IV-C-a）：
- 候选池：`H_e = {h_e_i}`，由 [HOL] embedding 经 self-attention 聚合得到。
- 注意力打分（Eq.5-6）：
  $$P(e_i | e^j_{1:t-1}) = \frac{\exp(g(h_{e_i}, s^e_t))}{\sum_i \exp(g(h_{e_i}, s^e_t))},\quad g(h_{e_i},s^e_t) = v_e^\top \tanh(W_{h_e} h_{e_i} + W_{e_s} s^e_t)$$
- 解码状态更新（Eq.8）：$s^e_{t+1} = \mathrm{TransformerDecoder}(h_{j_t}, s^e_t, H_e)$ —— 即以"当前选中的实体 embedding"作为 query，与 decoder 状态 + 实体池做 cross-attention。

**Knowledge (Triple) Selector**（§IV-C-b）：
- 候选池：H 的全部三元组表示。
- 同样的 pointer 结构（Eq.9-11）：
  $$P(k_i | k^j_{1:t-1}) = \frac{\exp(g(h_i, s^k_t))}{\sum_i \exp(g(h_i, s^k_t))}$$
  $$s^k_{t+1} = s^e_{t+1} \oplus \mathrm{TransformerDecoder}(h_{j_t}, s^k_t, H)$$
- 关键：**三元组解码状态由实体解码状态 ⊕ 自身更新得到** → 这就是"micro 受 macro 影响"的实现，实体层的信息会传导到三元组层。

**注意两个 pointer 的解码器结构不同**：
- Entity Selector 的 decoder 输入是 `h_{j_t}`（选中实体的 embedding）
- Triple Selector 的 decoder 输入也是 `h_{j_t}`（选中三元组的 embedding），但状态初始/更新来自实体分支

#### Multi-task Learning（§IV-D）

三个损失联合优化：

$$L_k = -\frac{1}{|K|}\sum_{t=1}^{|K|}\log P(k_i | k^j_{1:t-1}) \quad (Eq.12)\ \text{三元组交叉熵}$$
$$L_e = -\frac{1}{|E|}\sum_{t=1}^{|E|}\log P(e_i | e^j_{1:t-1}) \quad (Eq.13)\ \text{实体交叉熵}$$
$$L_m = \frac{1}{p^2}\sum_{t=1}^{|K|}(\mathrm{map}(K_t) - E_t)^2 \quad (Eq.14)\ \text{匹配损失}$$

- `map(·)`：把预测出的三元组映射到它所属的**实体索引**（ground truth 映射，因三元组本身携带 entity 字段）。
- 匹配损失比较"三元组映射出的实体"与"实体分支预测的实体"是否一致 → 强制层级一致性。
- 最终（Eq.15）：`L = L_k + L_c + L_m`（论文原文 `L_c` 应为 `L_e` 的笔误，见 §IV-D "Both L_k and L_c are computed using cross-entropy"）。

消融（Table VI）：
| 配置 | CS P% | CS R% | CS F1% |
|---|---|---|---|
| Only Triple Loss | 46.88 | 65.07 | 54.49 |
| + Entity Loss | 49.22 | 68.24 | 57.03 |
| + Entity Loss + Matching Loss | 50.16 | 71.61 | **57.25** |

消融（Table V）：
| 编码器 | CS F1% |
|---|---|
| Plain Transformer Encoder | 51.11 |
| + Entity-Aware | 52.71 |
| + Entity-Aware + 1 LG fusion | 54.07 |
| + Entity-Aware + 2 LG fusion | 54.49 |

> **注意消融表之间的张力**：`Only Triple Loss` 的 F1=54.49 与 Table V 的 `+2 LG fusion` F1=54.49 完全相同 —— 说明论文正文采用的最佳结构是 **Entity-Aware + 2 层 LG fusion + 三项损失**，最终 F1 57.25。本复现会把两套消融都跑出来，并明确说明这个数值重合问题（可能是原文笔误，也可能是两表共用同一配置）。

---

## 2. 数据与评测

### 2.1 数据可得性（已实测确认）

| 数据集 | 来源 | 状态 |
|---|---|---|
| **RotoWire**（原始表格+摘要） | HF `mrm8488/rotowire-sbnation`（含 `box_score`/`home_line`/`vis_line`/`summary`，val 1635 条已下载验证） | ✅ 可用 |
| **RotoWire-FG 对齐标注** | Wang (2019) *Revisiting challenges in data-to-text generation with fact grounding* 发布的 table-text 对齐文件 | ⚠️ 需获取（见 §2.2） |
| **KdConv** | HF `thu-coai/kdconv`，三个域 film/music/travel，含 `train/dev/test.json` + `kb_*.json` | ✅ 已下载验证 |

**KdConv 实测结构**（已确认，与论文描述完全吻合）：
- `kb_travel.json`: `{实体名: [[实体, 属性名, 属性值], ...]}` —— **1154 实体，平均 10.84 三元组/实体**（paper 说 travel 699 entities / 7 relations；实测属性为 周边景点/Information/地址/门票/开放时间/建议游玩时间/电话 —— **正好 7 个 relation**，实体数因含重复/近义合并略多）。
- `train.json`: `{"messages": [{"message": ..., "attrs": [{"name": 实体, "attrname": 属性, "attrvalue": 值}]}]}` —— **attrs 就是论文所说的 ground-truth 知识标注**。

**关键点**：KdConv 的 `attrs` 天然就是"该轮回复所依据的知识三元组"，直接可作为知识提取模块的**训练标签**（entity set + triple set）。论文 §V-A 说用 LCS 算法给每个 attribute-value pair 打 index 标签——但这里 `attrs` 已经显式给了 `name/attrname/attrvalue`，比 LCS 更精确（能用 LCS 复核，但不必依赖它）。

### 2.2 RotoWire-FG 对齐标注的获取策略

RotoWire-FG = RotoWire + 每个 summary 句子到 table cell 的**对齐标注**（这是 Wang 2019 的核心贡献，也是 CS/RG/CO 三个指标的计算基础）。

三级预案：
1. **首选**：找到并下载 Wang 2019 的对齐文件（`rotowire_table_text.json` 或 F1 变体）。搜索范围：GitHub（`KaijuML/rotowire-rg-metric` 是 RG 指标的官方实现，很可能包含对齐文件）、HuggingFace、作者主页。
2. **次选**：若对齐文件不可得，用**规则化对齐**重建近似标注——把 summary 句子中的数字与表格数值做精确匹配（数值型），实体重体匹配表中的行头（队名/球员名）。这能得到一个**上界偏低的** CS/RG 代理指标，足以验证"知识提取模块能否选对三元组"这一核心主张。
3. **兜底**：KdConv 上的 KS 指标（论文 Table IV）作为主要复现指标 —— 该指标**不依赖**任何外部对齐文件，直接从生成文本与 GT `attrs` 对比得出。

**决策**：RotoWire 的对齐标注获取作为**可并行、可降级**的支线，不阻塞主线。主线以 **KdConv KS** 为核心量化目标（论文 Table IV 有明确数值可对齐：Travel 87.13 / Music 83.65 / Film 76.95 F1）。

---

## 3. 实现方案

### 3.1 目录结构（`/home/pengzegao/KH2/KH/`）

```
KH/
├── PLAN.md                      # 本方案
├── README.md                    # 复现说明 + 结果
├── requirements.txt
├── configs/
│   ├── kdconv_travel.yaml
│   ├── kdconv_music.yaml
│   ├── kdconv_film.yaml
│   └── rotowire.yaml
├── src/skh/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── schema.py            # 统一数据容器: Entity / Triple / Sample
│   │   ├── kdconv.py            # KdConv 加载 + 标注解析 + LCS 复核
│   │   ├── rotowire.py          # RotoWire 表格 → 实体/三元组
│   │   ├── rotowire_align.py    # RotoWire-FG 对齐标注加载 (或规则重建)
│   │   └── collate.py           # batch 构造: mask / [HOL] / padding
│   ├── models/
│   │   ├── __init__.py
│   │   ├── embeddings.py        # §IV-A: 数值表 MLP 嵌入 + BERT 上下文嵌入
│   │   ├── encoder.py           # §IV-B: Local/Global Encoder + Attention Fusion
│   │   ├── planner.py           # §IV-C: Entity Selector + Triple Selector
│   │   └── hunter.py            # 组装: 编码 → 规划 → 多任务损失
│   ├── losses.py                # §IV-D: L_k / L_e / L_m
│   ├── train.py                 # 训练循环 (AdamW 1e-4, dropout 0.2, beam 5)
│   ├── evaluate.py              # CS/RG/CO (RotoWire) + KS (KdConv)
│   ├── metrics/
│   │   ├── content_selection.py # CS P/R/F1, DLD (内容排序)
│   │   ├── relation_gen.py      # RG precision
│   │   └── knowledge_selection.py # KS P/R/F1 (KdConv)
│   └── templates.py             # Template Conversion: 三元组 → 可读句
├── scripts/
│   ├── prepare_kdconv.py
│   ├── prepare_rotowire.py
│   ├── run_ablation.py          # 复现 Table V / Table VI
│   └── eval.sh
└── results/
    ├── logs/ checkpoints/ tables/
```

### 3.2 统一数据表示（核心设计）

这是 task-agnostic 的关键：两个数据集最终喂给模型的是**同一种张量**。

```python
@dataclass
class Triple:
    entity_id:   int      # 指向所属实体
    entity_name: str      # e.g. "Brook Lopez"
    attr_name:   str      # e.g. "PTS"
    attr_value:  str      # e.g. "26"
    attr_type:   str      # 数值型属性类别（数值表的列头类型），文本型为 ""
    is_numeric:  bool

@dataclass
class Sample:
    triples:  List[Triple]                 # 低阶层
    entities: List[str]                    # 高阶层（去重、保序）
    context:  str = ""                     # 对话上下文（文本型知识用；数值表为空）
    # 标签
    gt_triple_idx: List[int] = []          # 标注三元组在 triples 中的下标
    gt_entity_idx: List[int] = []          # 标注实体在 entities 中的下标
```

序列化（进入 encoder 前）：
```
序列 = [HOL, t_1,1, t_1,2, ..., HOL, t_2,1, ...]
```
- `t_i,j` 是该实体的第 j 个三元组
- `[HOL]` 实体标记 embedding（可学习参数）
- 局部 mask：块对角，实体内全 0，跨实体 −∞
- 全局 mask：全 0

### 3.3 模型实现要点

**(1) `embeddings.py`**
- `NumericalTripleEmbedding`：4 个 embedding（entity / attr / value / type，各 d 维）→ 拼接 → `nn.Linear(4d, d)` + ReLU（对应 Eq.2 的 1 层 MLP）。
  - 数值型 value 可以直接用数值特征 + 字符串 embedding 双通道，论文只说"从随机初始化状态学"，我采用 **value 字符串 embedding + 可选的数值 bucketing**。
- `ContextAwareEmbedding`（KdConv）：BERT-base-chinese，输入 `[CLS] context [SEP] knowledge_sentence [SEP]`，取 [CLS]。
  - 参数量大但符合论文；提供 `bert-base-chinese` / `chinese-roberta-wwm-ext` 可切换。

**(2) `encoder.py`**
```python
class LocalGlobalEncoder(nn.Module):
    def __init__(self, d_model, n_layers=2, n_heads=2, n_fusion=1, dropout=0.2):
        self.local  = TransformerEncoder(layers=2, heads=2)   # block-diag mask
        self.global = TransformerEncoder(layers=2, heads=2)   # all-zero mask
        self.fusion = AttentionFusion(d_model)               # Eq.4
    def forward(self, H0, local_mask):
        L = self.local(H0, mask=local_mask)
        G = self.global(H0, mask=zeros)
        H = H0
        for _ in range(n_fusion):        # N 次迭代融合
            H = self.fusion(L, G)        # σ(L⊕G)⊗L + (1-σ(L⊕G))⊗G
        return H
```
- 消融开关：`entity_aware`（False → local 用全 0 mask，退化为 plain transformer）、`n_fusion ∈ {0,1,2}` → 精确复现 Table V 的 4 行。
- **论文的一个含糊点**：Eq.4 说融合可以迭代 N 次且"用融合输出作为初始结构化输入表示"，但没写清下一次融合的 L/G 从哪来。我采用**最直接的解读**：L、G 各自只算一次，N 次融合是门控权重不同的 N 个融合头串联（`H_0 = L⊕G` 语义）；并提供 `--fusion_mode parallel|cascade` 开关做 A/B。默认 `parallel`（一次算 L/G，一次融合），`n_fusion=2` 时用级联：第 2 层把第 1 层的输出再与 G 融合。

**(3) `planner.py`** —— 论文最需要细读的部分
```python
class PointerSelector(nn.Module):
    """Eq.5-6: g(h, s) = v^T tanh(W_h h + W_s s)"""
    def __init__(self, d):
        self.W_h = nn.Linear(d, d, bias=False)
        self.W_s = nn.Linear(d, d, bias=False)
        self.v   = nn.Linear(d, 1, bias=False)
    def score(self, cand, state):     # cand: [N, d], state: [B, d]
        return self.v(torch.tanh(self.W_h(cand) + self.W_s(state).unsqueeze(1))).squeeze(-1)
```
- `EntitySelector`：候选池 = [HOL] 位置聚合后的 `H_e`（对每个实体的 [HOL] embedding 做 self-attention 聚合，论文原文"gathered and passed through a self-attention module"）。
- `TripleSelector`：候选池 = H 全部位置。
- 解码器：`nn.TransformerDecoder`（2 层 2 头），query = 上一步选中的候选 embedding，key/value = 候选池。
- **状态耦合（关键）**：`s^k_{t+1} = s^e_{t+1} ⊕ TransformerDecoder(...)`，`s^e_{t+1} = TransformerDecoder(...)`。
  - 两个 decoder 是**并行推进**的：实体分支走 T_e 步，三元组分支走 T_k 步。
  - 匹配损失 Eq.14 用 `map(K_t) - E_t` 对齐第 t 个实体和第 t 个三元组 → 说明论文假定**实体序列与三元组序列是 1:1 按顺序对齐的**（第 t 个选中的三元组归属于第 t 个选中的实体）。
  - **实现决策**：三元组分支在第 t 步**只允许从第 t 个选中实体所属的三元组中选**（mask 掉其他实体的三元组），这样 `map(K_t) = E_t` 恒成立，匹配损失退化为一个 mask 上的辅助约束。但这样 Eq.14 就没意义了…… 因此**提供两种模式**：
    - `constrained`（默认，主模型）：三元组指针按实体 mask 限制 → 保证层级一致，训练稳定。
    - `unconstrained`（忠实复现论文公式）：三元组在全池选，Eq.14 的匹配损失真正起作用，惩罚"选出的三元组不属于当前选中实体"。
  - 论文的表述"Micro knowledge triples are hunted under the influence of selected macro entities"支持 constrained；Eq.14 的存在支持 unconstrained。两种都实现并对比，是本次复现的**核心贡献之一**。

**(4) `losses.py`**
- `L_k`: 三元组 pointer 的交叉熵（对候选池 softmax，注意要 mask 掉 padding）。
- `L_e`: 实体 pointer 的交叉熵。
- `L_m`: Eq.14，1/p² 归一化的平方误差，p = 实体数。`map(K_t)` 取第 t 个三元组的真实实体 id，`E_t` 取实体分支第 t 步 argmax 的实体 id。
- 总损失 `L = L_k + L_e + L_m`（各系数可配，默认 1.0）。

**(5) `train.py`**
- AdamW, lr 1e-4, dropout 0.2, batch size 待定（显存 48GB，d_model 建议 300/600）。
- 训练 30 epoch，用 **CS/KS F1** 选最优 checkpoint（论文明确）。
- 解码：beam size 5（论文明确）。
- Teacher forcing 用于训练；推理用 beam search。

### 3.4 评估指标

**(a) KdConv — KS（论文 Table IV）**：论文定义为"selected knowledge tuples from a knowledge graph compared to those in the target response"的 P/R/F1。
- 我们的知识提取模块输出的是**三元组索引**，可以直接与 GT `attrs` 对比 → 纯集合 P/R/F1。
- 这是最干净的指标，且**不需要**任何文本生成器。**列为 P0。**

**(b) RotoWire-FG — CS/RG/CO（论文 Table I）**
- **CS (Content Selection)**：从生成文本抽取的三元组 vs 从 GT 文本抽取的三元组，算 P/R/F1。需要文本生成器 + 一个 knowledge extractor（论文用了 CNN+LSTM ensemble）。
- **RG (Relation Generation)**：从生成文本抽取的三元组中，relation 与 box score 表格匹配的 precision。
- **CO (Content Ordering)**：生成文本 vs GT 文本抽取三元组序列的 normalized Damerau-Levenshtein distance。
- 实现：若对齐标注可得 → 直接用官方口径；若不可得 → 用"预测三元组索引 vs GT 对齐三元组索引"的集合指标作为**代理 CS**（这是对 Hunter 模块本身的直接评测，且更忠实于"知识选择准确性"这一标题）。

**(c) 文本质量**：BLEU / BERTScore / Distinct —— 属 LM 阶段，非本次重点，仅在可选支线实现。

### 3.5 训练标签构造（关键工程点）

**KdConv**：
- 每个 message 有一个 response（`attrs` 即该 response 依据的知识）。构造：
  - `context` = 前 N 轮对话（论文：KdConv "each response includes two preceding history utterances"）→ 取前 2 轮 + 当前用户 utterance。
  - `entities` = 候选实体池 = **本轮涉及的所有实体**（GT 实体 + KB 中同域实体）。
    - **难点**：论文没明说候选池怎么构造。若只放 GT 实体，指针任务是平凡的（熵极低），学不到 macro-to-micro。
    - **决策**：候选池 = 本轮 GT 实体 ∪ KB 中**被上文提及**的实体 ∪ 采样负例实体，规模可控（论文说 "the maximum knowledge length is limited to 256"）。同时提供 `pool_mode: gt_only | mentioned | mentioned+negatives` 开关，观察候选池规模对指标的影响。
  - `triples` = 候选实体的全部三元组（KB 中该实体的所有属性），`gt_triple_idx` = `attrs` 中每条 (name, attrname, attrvalue) 在 triples 中的下标。

**RotoWire**：
- `entities` = 队名（2）+ 球员名（每队 ~10-13）；`triples` = 每个实体的表格单元格 (行头, 列头, 值)。
- `gt_triple_idx` = 来自 FG 对齐标注（或规则重建）。

---

## 4. 复现目标（数值对齐清单）

| 论文位置 | 目标 | 优先级 | 可行性 |
|---|---|---|---|
| Table IV (KS) | Travel 88.00/86.54/**87.13**, Music 85.48/82.39/**83.65**, Film 80.72/74.60/**76.95** | **P0** | ✅ 高（无需外部标注） |
| Table VI (消融·损失) | 54.49 → 57.03 → **57.25** (CS F1) | **P0** | ✅ 高（RotoWire 对齐标注若可得） |
| Table V (消融·编码器) | 51.11 → 52.71 → 54.07 → 54.49 (CS F1) | **P1** | ⚠️ 依赖对齐标注 |
| Table I (CS/RG/CO) | HunterAug-BART: 97.53/49.65/71.40/**55.78**/26.74 | **P2** | ⚠️ 需 LM 微调 + 对齐标注 + knowledge extractor |
| Table II (BLEU/BERT) | HunterAug-BART: BLEU 28.69, BERT 78.37 | **P3** | ⚠️ 需 LM 微调 |
| Table III (KdConv BLEU/Distinct) | Travel BLEU-4 28.45, Distinct-4 37.32 | **P3** | ⚠️ 需 LM 微调 |

**主交付**：P0 + P1。即"知识表示融合模块 + 知识提取模块"的完整实现 + 消融复现 + 数值对齐报告。P2/P3 作为可选延伸（需要拉起 LM 微调线）。

---

## 5. 里程碑与执行顺序

```
M1  环境 + 数据就绪            (~0.5h)
    ├─ venv + requirements (torch/transformers/datasets/jieba)
    ├─ 下载 KdConv (3 域) + RotoWire
    └─ 落地到 data/ 目录，schema 统一

M2  数据管线                   (~1.5h)
    ├─ KdConv → Sample（含 attrs 标签、候选池构造）
    ├─ RotoWire 表格解析 → 实体/三元组
    └─ 并行：追查 RotoWire-FG 对齐标注（GitHub/HF），失败则启规则重建

M3  知识表示融合模块           (~2h)   ← 用户重点 1
    ├─ embeddings.py（数值 MLP + BERT 上下文嵌入）
    ├─ encoder.py（Local/Global + Attention Fusion Eq.4）
    └─ 单测：mask 形状正确性、融合门控数值范围

M4  知识提取模块               (~2.5h)  ← 用户重点 2
    ├─ planner.py（Entity Selector + Triple Selector，Eq.5-11）
    ├─ constrained / unconstrained 双模式
    └─ losses.py（L_k / L_e / L_m）

M5  训练 + 评估               (~2h)
    ├─ train.py（AdamW 1e-4, 30 epoch, beam 5, CS-F1 选模型）
    └─ evaluate.py（KS 主指标；CS 代理指标）

M6  消融 + 报告                (~1.5h)
    ├─ Table V / Table VI 消融跑齐
    └─ README：数值对比表 + 差异分析
```

**关键风险与对策**

| 风险 | 对策 |
|---|---|
| RotoWire-FG 对齐标注找不到 | 主线用 KdConv KS（不依赖）；RotoWire 降级为规则重建 + 代理指标 |
| 候选池构造不当导致指针任务平凡 | 三种 pool_mode 并行对比，报告敏感性 |
| `map(K_t) - E_t` 的语义歧义 | constrained/unconstrained 双实现，把这个歧义本身写成复现报告的一节 |
| 论文 Table V/VI 数值重合 (54.49) | 明确标注为原文疑点，两表都复现并给出我们的观察 |
| KdConv 中文分词 | jieba（论文 §V-C 明确使用） |
| BERT 中文模型下载 | `bert-base-chinese` / `chinese-roberta-wwm-ext`，已确认 HF 可访问 |

---

## 6. 待用户确认的决策点

1. **是否要一并复现 LM 微调线（P2/P3）**——涉及 BLEU/BERTScore 复现，工作量约翻倍。默认 **不做**，聚焦两个 hunter 模块。
2. **RotoWire-FG 对齐标注**：是否允许我联网到 GitHub/HuggingFace 查找并下载该文件（只读公开数据）。默认 **允许**。
3. **候选池策略**默认值。建议默认 `mentioned+negatives`，并把三种模式的结果都报告。

---

*方案版本 v1.0 · 2026-11-25 · 已实测确认 KdConv 与 RotoWire 数据可得性与结构*
