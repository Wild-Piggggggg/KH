# 链式消融 + 预训练 Embedding 初值结果（2026-12-15）

> 数据：`data/rebuild_rotowire_fg_ablation_all_present`（官方划分 5162/1125/1119）
> 环境：`/home/pengzegao/anaconda3/envs/HW/bin/python`，GPU 0–3
> 指标：CS = 预测三元组下标集合 vs GT content plan（micro 平均）
> 本报告全部为 **seed 42 单 seed**，早停 patience=5（按验证集 CS F1，min_delta=0）

---

## 1. 链式消融（逐层累加组件）

配置：`configs/ablation/constrained_chain/c1_plain.yaml` … `c7_matching_loss.yaml`
结果：`results/ablation/constrained_chain_20261215/<config>__s42/`

每行在前一行基础上**只加一个组件**：

| 链 | 累计组件 | best ep | val CS F1 | **test CS F1** | Δ | 曲线均值 |
|---|---|---:|---:|---:|---:|---:|
| C1 | 纯 Transformer 编码器基线 | 1 | 21.26 | **17.45** | — | 13.91 |
| C2 | + 实体感知局部掩码 | 5 | 14.41 | **18.73** | +1.27 | 11.97 |
| C3 | + 1 层 LG 融合 | 2 | 21.14 | **17.11** | −1.61 | 14.89 |
| C4 | + 2 层 LG 融合 | 2 | 19.62 | **17.57** | +0.46 | 13.97 |
| C5 | + constrained planner | 1 | 19.75 | **18.83** | +1.25 | 9.09 |
| C6 | + 实体选择损失 $L_e$ | 2 | 53.15 | **57.11** | **+38.28** | 51.08 |
| C7 | + 匹配损失 $L_m$（完整模型） | 1 | 52.94 | **53.60** | −3.51 | 51.25 |

（各配置 epoch 数：C1 6、C2 10、C3 7、C4 7、C5 6、C6 7、C7 6，均因早停而提前结束。）

### 解读

- **$L_e$ 是唯一起决定作用的组件**（+38.28 pp），实体 F1 同步从 24.6 升到 75.4。没有实体指针监督，constrained planner 的实体预测基本未训练，会门控掉绝大多数三元组候选。
- 编码器侧组件（实体感知掩码、LG 融合层）每层仅 ±1~2 pp，处于单 seed 噪声带内，**无法判定方向**。C3 为负、C4 回正，本身就是噪声的表现。
- C7 比 C6 低 3.51 pp，但两者验证曲线几乎重合（C6：51.91→53.15→50.42…；C7：52.94→51.53→50.67…），差异来自 best-epoch 的随机尖峰，**不能据此认为 $L_m$ 有害**。
- C2 的 val F1 仅 14.41 但 test 为 18.73，说明验证集单点选模型本身也不可靠。

---

## 2. 预训练 Embedding 初值

配置：`configs/embedding/{mpnet_pca,mpnet_raw,qwen3_pretrained,qwen3_raw}_a7.yaml`
结果：`results/embedding_20261215/<config>__s42/`

这四个配置都是 `entity_joint` 规划器 + 完整损失（$w_e=w_m=1$），唯一差异是 embedding 表初值来源（表本身仍参与训练，模型结构不变）：

| 配置 | 预训练模型 | 投影 | d_model | best ep | val CS F1 | **test CS F1** | Entity F1 | 曲线均值 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `mpnet_pca` | all-mpnet-base-v2 | PCA | 600 | 8 | 53.77 | **55.81** | 78.12 | 51.01 |
| `mpnet_raw` | all-mpnet-base-v2 | raw | 768 | 7 | 54.28 | **54.48** | 77.47 | 51.02 |
| `qwen3_pca` | Qwen3-Embedding-0.6B | PCA | 600 | 1 | 51.08 | **54.30** | 77.20 | 49.16 |
| `qwen3_raw` | Qwen3-Embedding-0.6B | raw | 1024 | 7 | 54.05 | **54.20** | 77.36 | 51.46 |

### 解读

- 四个变体 test CS F1 落在 54.20–55.81，全部处于主实验多 seed 的噪声带（53.71 ± 0.86）之内。**目前没有证据表明预训练 embedding 初值带来显著提升。**
- 最优 epoch（7–8，qwen3_pca 除外）比主实验的 1–2 晚，这几个 run 的过拟合出现得较晚；但 qwen3_pca 仍在 ep1 达峰。
- 注意：此处是 `entity_joint` 路径，与主实验/链式消融的 `constrained` 路径不同，横向比较应以同路径基线为准。

---

## 3. 与 leave-one-out 消融的对照

LOO 见 `MAIN_MULTISEED_ABLATION_20261214.md` §3。同一组件的两种测法：

| 组件 | LOO：去掉它 | 链式：加上它 | 一致性 |
|---|---|---|---|
| entity-aware 掩码 | +1.24 | +1.27 | 符号相反 |
| LG 融合层 | −0.11 / −0.88 | −1.61 / +0.46 | 均在 ±2 内，方向不稳 |
| constrained planner | −0.90 | +1.25 | 符号相反 |
| 实体损失 $L_e$ | **−17.18** | **+38.28** | 方向一致，量级不同 |
| 匹配损失 $L_m$ | −1.97 | −3.51 | 符号相反 |

差异来源：

1. **$L_e$ 的 −17 与 +38 不可直接比较**：LOO 的 `no_entity_loss` 保留 $w_m=1$，而链式 C5 是 $w_e=0$ 且 $w_m=0$。$L_m$ 也可能间接监督实体指针，故 LOO 跌幅约为链式的一半。要分离需补一个 `constrained + w_e=0 + w_m=0 + n_fusion=1` 的 run。
2. **链式是累积的，LOO 是单点的**：前者叠加组件间交互，后者衡量在完整模型上的边际贡献，二者回答不同问题。
3. **选择效应压过小效应**：单 seed、最优 epoch 在 1–8 间随机跳动，seed 间标准差 0.86，±1~2 pp 的差全部不可区分。
4. **早停不改变选点**：checkpoint 仍按"验证集最优"选，早停只截掉尾部。
5. **基线不完全相同**：LOO 基线 `n_fusion=1`，链式 C7 为 `n_fusion=2`，二者相差 1.36，已在噪声内。

---

## 4. 结论与下一步

有强证据的结论只有一条：**实体指针的监督（$L_e$）是 constrained 路径能工作的前提**，两套实验都支持。其余组件（融合层数、entity-aware、constrained 约束、$L_m$、预训练 embedding）目前都无法从单 seed 数据读出可靠符号。

建议：

1. 对 C5/C6/C7、LOO 的 `no_matching_loss`、以及四个 embedding 配置各补 3–4 个 seed。
2. 统一在固定 epoch（如前 5 个 epoch 的曲线）上比较，绕开 max-selection。
3. 补 `constrained + w_e=0 + w_m=0 + n_fusion=1`，分离 $L_e$ 与 $L_m$ 的交互。
4. 过拟合仍是根本问题（最优 epoch 普遍在 1–8）：试更小 `d_model`、加大 dropout / weight decay。
