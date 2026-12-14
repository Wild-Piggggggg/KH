# KH

复现论文 **《Towards Improving Interpretability of Language Model Generation through a Structured Knowledge Discovery Approach》**（Liu et al., 2025）中的 **Structured Knowledge Hunter (SKH)** 模型。

## 项目简介

Structured Knowledge Hunter 采用"宏观到微观"的两层指针网络结构：先从候选实体池中选出**实体**（macro），再在选中实体的约束下选出**三元组**（micro）。配合 Local-Global Encoder 与 Attention Fusion，实现结构化的知识发现与更可解释的生成。

## 模型结构

```
输入三元组序列
   │
   ├─► Numerical Triple Embedding  (§IV-A)   实体/属性/值/类型 + 数值分桶
   ├─► Positional Encoding
   ├─► Local-Global Encoder        (§IV-B)
   │     ├─ Local  Encoder: 块对角 mask（同实体内可见，跨实体不可见）
   │     ├─ Global Encoder: 全局 mask
   │     └─ Attention Fusion (Eq.4):  H = σ(L⊕G)⊗L + (1−σ(L⊕G))⊗G
   └─► Hierarchical Knowledge Planner (§IV-C)
         ├─ Entity Selector:  从 [HOL] 候选池选实体
         └─ Triple Selector:  在实体约束下选三元组

多任务损失:  L = L_k (三元组) + L_e (实体) + L_m (层级匹配)
```

## 目录结构

```
KH/
├── configs/
│   ├── rotowire_main.yaml        # 训练配置（唯一数据集，默认）
│   ├── rotowire_pretrained.yaml  # 预训练语义初始化（扩展实验）
│   ├── rotowire_rebuilt.yaml     # 重建实验基准配置（n_fusion=2）
│   ├── rotowire_eq11_review.yaml # Eq.11 复核消融基准配置
│   └── ablation_v3_baseline/     # v3 七组基线（run_ablation_v3_pretrained.py 读取）
├── scripts/
│   ├── build_src_from_raw.py    # 从原始 RotoWire 构建 src/tgt
│   ├── split_valid.py           # 划分 train/val/test
│   ├── train.py                 # 训练 + 评测主入口
│   ├── run_ablation.py          # 消融实验（Table V / VI / P）
│   ├── eval_final.py            # 解码超参细搜 + 测试集最终评测
│   ├── tune_decode.py           # 验证集上网格搜索解码超参
│   ├── diag_decode_budget.py    # 解码策略诊断对比
│   ├── precompute_pretrained_vectors.py  # 离线预计算预训练语义向量
│   ├── test_model.py            # 单元自检（29 项）
│   ├── test_pretrained_vectors.py # 预训练初始化自检
│   ├── test_ablation_configs.py  # 消融行可比性检查
│   ├── verify_alignment.py     # 数据对齐校验
│   └── validate_generator.py    # 生成结果校验
├── src/skh/
│   ├── data/                    # 数据 schema / collate / RotoWire 加载
│   ├── models/
│   │   ├── embeddings.py        # 数值三元组嵌入
│   │   ├── pretrained_vectors.py # 预训练语义向量（表面形式 + PCA 投影）
│   │   ├── encoder.py           # Local-Global Encoder + Attention Fusion
│   │   ├── planner.py           # 分层知识规划器（实体/三元组指针）
│   │   └── hunter.py            # Structured Knowledge Hunter 主体
│   ├── losses.py                # 多任务损失
│   └── metrics/
│       └── content_selection.py # CS / Entity / Hierarchy 指标
├── DECODE_FIX.md                # 解码逻辑修复记录
├── PRETRAINED_EMB.md            # 预训练语义初始化（设计决策与踩坑记录）
├── PRETRAINED_EMB_V3.md         # v3 消融 + 预训练初始化（配对实验设计）
├── QWEN3_A7_RESULT.md           # Qwen3-Embedding A7 完整实验结果（2026-12-04）
└── PLAN.md                      # 实现计划
```

## 环境准备

> **实验环境统一使用 `HW`**：`/home/pengzegao/anaconda3/envs/HW/bin/python`
> （PyTorch 2.14 + CUDA 13.0 + transformers 5.20，8× RTX 5880 Ada）。
> 下文所有 `python` 均指该解释器。

```bash
pip install -r requirements.txt
```

需要 PyTorch（>=2.0）与一张 GPU（训练用）。

预训练语义初始化额外需要 **Qwen3-Embedding-0.6B** 模型权重（已拉取到
`/home/pengzegao/models/Qwen3-Embedding-0.6B`，1.2 GB，BF16）：

```bash
CUDA_VISIBLE_DEVICES=0 /home/pengzegao/anaconda3/envs/HW/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='Qwen/Qwen3-Embedding-0.6B',
                  local_dir='/home/pengzegao/models/Qwen3-Embedding-0.6B',
                  ignore_patterns=['*.onnx','*.gguf','openvino/*'])"
```

## 数据准备

数据集与模型权重**不包含在仓库中**，需自行准备。

**唯一的数据集**是自行抓取重建的大数据集
`data/rebuild_rotowire_fg_ablation_all_present`——官方 train/valid/test
划分，train 5162 / valid 1125 / test 1119，vocab 1246。

```bash
# 目录结构
data/rebuild_rotowire_fg_ablation_all_present/
├── train/  src.txt  plan_ids.txt  tgt.txt  official_row_map.json
├── valid/  （同上）
├── test/   （同上）
├── pretrained/                    # 预训练语义向量缓存
└── audit.json  AUDIT.md           # 审计报告
```

> **2026-12-04 清理**：早期还并存过 `data/rotowire_fg`（官方发布物）、
> `data/local`（官方 valid 重划分的小数据集）、`data/rebuild_rotowire_fg`
> （原始重建工作区，含 NBA 原始响应缓存）与 `data/rebuild_rotowire_fg_ablation_smoke`
> （冒烟子集），均已删除。保留的实验视图是**自足**的：加载、训练、评估
> 都不依赖已删除的目录。
>
> `scripts/prepare_rebuilt_ablation.py` 保留了视图的生成逻辑与审计方法，
> 但其默认源目录已不存在，无法直接运行——留作方法学溯源。

> **旧的小数据集**（把官方 valid 重划分成 train/val/test，900/112/113，
> vocab 1190）已删除，仅在历史文档的数值对比中作为量级参照出现。
> 其配置 `configs/rotowire_small.yaml` 也已一并删除。
>
> 两者的关键差异不只是量级：未见实体比例在小数据集是 12.9%，
> 在大数据集是 0.0%（官方划分下同赛季球员高度重叠）。这直接影响
> 「预训练语义初始化」这类泛化类改动的动机，见
> [`PRETRAINED_EMB_V3.md`](PRETRAINED_EMB_V3.md)。

## 训练

```bash
python scripts/train.py --config configs/rotowire_main.yaml
```

训练过程中会在 `results/<output_dir>/` 下产出：

- `checkpoints/best.pt` — 按验证集 CS F1 保存的最优权重
- `logs/train.log` — 训练日志
- `tables/summary.json` — 每个 epoch 的指标历史

## 评测

解码期超参（`max_entities` / `triples_per_entity` / `beam_size`）不参与训练，
应在**验证集**上网格搜索确定，再原封不动应用到测试集：

```bash
# 1) 验证集上网格搜索
python scripts/tune_decode.py --split val

# 2) 细搜 + 测试集最终评测
python scripts/eval_final.py --ckpt results/ablation_v3_20261125/plus_matching/checkpoints/best.pt
```

## 自检

```bash
python scripts/test_model.py
python scripts/test_pretrained_vectors.py
python scripts/test_ablation_configs.py
```

覆盖 mask 结构、Attention Fusion 数值、encoder 数值稳定性（NaN）、
端到端前向/解码、多任务损失、constrained 约束、GT 分组对齐。

后两个是预训练语义初始化专用：

- `test_pretrained_vectors.py` — 表面形式归一化、数值排除、PCA+白化尺度、
  缓存读写与四重失效校验、embedding 接线、端到端可训练性。
- `test_ablation_configs.py` — **消融行可比性检查**：确认 Table P 的
  `pretrained` 行与 `entity_aware_lg1` 行逐项一致（唯一差异是
  `pretrained_emb`），且 `--table all` 仍只跑原来的 6 行。这类 bug 不会
  报错，只会安静地给出不可比的数字，所以用机器检查兜住。

## 可选：预训练语义初始化

论文 §IV-A 明确 embedding "from randomly initialized states"，默认配置
（`configs/rotowire_main.yaml`）严格遵循这一点。

作为**扩展实验**，可以用预训练语言模型编码词表，作为 embedding 表的
**初值**（表本身仍然参与训练，模型结构与运行时开销均不变）：

```bash
# 1) 离线预计算并缓存（可选，train.py 会在缓存缺失时自动重建）
python scripts/precompute_pretrained_vectors.py \
    --model sentence-transformers/all-mpnet-base-v2

# 2) 训练
python scripts/train.py --config configs/rotowire_pretrained.yaml
```

也可以换用 **Qwen3-Embedding-0.6B**（decoder-only，1024 维）：

```bash
# 模型已拉取到本地 /home/pengzegao/models/Qwen3-Embedding-0.6B
python scripts/precompute_pretrained_vectors.py \
    --model /home/pengzegao/models/Qwen3-Embedding-0.6B \
    --dtype bfloat16

python scripts/train.py --config configs/rotowire_qwen3_pretrained.yaml
```

机制与关键约束：

| 项 | 说明 |
|---|---|
| 覆盖范围 | 仅**非数值** token（entity / attr / type + 非数值 value）；数值型属性值继续走分桶通道 |
| 表面形式 | `Greivis_Vasquez` → `Greivis Vasquez`，`REB` → `rebounds`（见 `ATTRIBUTE_GLOSSARY`） |
| 投影 | **分通道** PCA（768/1024 → 600），全局缩放到 std = 1.0 对齐 `N(0,1)` 初始尺度；不做逐维白化（会破坏语义，见 `PRETRAINED_EMB.md`） |
| 池化方式 | **按模型自动选**（`ENCODER_SPECS`）：mpnet → `mean`；Qwen3 → `last_token` + `padding_side='left'`（decoder-only 官方取法，写错会静默拿到 padding 位置的向量） |
| 可训练性 | embedding 表与投影均继续训练，**不是**冻结参数 |
| 数值排除理由 | MiniLM 上 `26`↔`7` 相似度 0.58、`26`↔`0.462` 仅 0.31——反映的是字符串长度而非量级，属噪声 |

> **实测提醒**：Qwen3-Embedding 是 instruction-tuned **检索**模型，向量高度各向异性，
> 在属性名上的语义区分度（相关对 − 无关对）只有 mpnet 的 **1/9**（0.026 vs 0.230），
> 这是模型固有属性、投影侧无法修复。详见 `PRETRAINED_EMB.md` 的
> 「编码器对比」小节。

对应的消融行是 Table V 的 `+ Pretrained Semantic Init`（与 `entity_aware_lg1`
逐项相同，唯一差异是初值来源）。

```bash
python scripts/run_ablation.py --table P --gpus 0
```

实测结果（`results/ablation_pretrained_20261202/`，30 epochs，seed=42）：

| 配置 | Epoch | CS P% | CS R% | CS F1% | Entity F1% |
|---|---:|---:|---:|---:|---:|
| 随机初始化（baseline） | 4 | 70.15 | 61.81 | 65.72 | 77.33 |
| **预训练语义初始化** | 4 | **71.24** | **62.77** | **66.74** | **77.84** |

CS F1 **+1.02 pp**。但逐 epoch 符号检验（30 个 epoch 中 20 个更高，
p = 0.0987）**未达 0.05 显著性**，且该量级与本项目已知的单 seed 方差相当
（历史消融表 66.05 vs 本次重跑 65.72，差 0.33 pp）。因此这是一个
**小幅、方向一致但尚未确证**的增益，要下结论需多 seed 重复。

注意：论文 §IV-A 规定随机初始化，因此该行**不是论文条件的复现**，
仅作为扩展对照；原 Table V / VI 的 baseline 行保持不变。

## 当前结果

在**自行抓取重建的大数据集**上（官方 train/valid/test 划分，
train 5162 / valid 1125 / test 1119，vocab 1246），七组消融
（A1–A7，见 [`ABLATION.md`](ABLATION.md) 与 `results/ablation_v3_20261125/`）：

| ID | 配置 | planner 路径 | 测试 CS F1% |
|---|---|---|---:|
| A1 | Global（Plain Transformer） | `triple_only` | 54.97 |
| A2 | Local + Global（L+G 直接相加） | `triple_only` | 54.58 |
| A3 | + 1 LG Fusion | `triple_only` | 54.23 |
| A4 | + 2 LG Fusion（仅 Triple） | `triple_only` | 54.95 |
| A5 | + Entity State Only（无实体预测） | `entity_state_only` | 55.83 |
| A6 | + Entity Prediction / Entity Loss | `entity_joint` | 55.78 |
| A7 | + Matching Loss（完整 Hunter） | `entity_joint` | 54.41 |

> 数据集说明：原始标签、官方顺序、重复样本全部保留，只跳过输入缺失的行
> （train 70 行、valid 0 行、test 0 行）。详见
> `data/rebuild_rotowire_fg_ablation_all_present/AUDIT.md`。

> 早先基于**旧小数据集** `data/local`（把官方 valid 重划分，900/112/113，
> vocab 1190）的解码修复结果已于 2026-12-04 随数据集一并归档删除。
> 历史数值（修复解码后 CS F1 = 59.52）记录如下，仅作量级参照：
>
> | | CS Precision | CS Recall | CS F1 | Entity F1 | Hierarchy F1 |
> |---|---|---|---|---|---|
> | 修复解码前 | 77.40 | 14.95 | 25.06 | 73.65 | 93.93 |
> | **修复解码后** | **63.54** | **55.98** | **59.52** | 76.00 | 86.91 |

论文 Table VI 最优配置（+ Entity Loss + Matching Loss）参考值为
CS F1 = 57.25。解码逻辑的三处结构性缺陷及其修复过程详见
[`DECODE_FIX.md`](DECODE_FIX.md)。

> 注：本地数据集样本量约为论文的 1/5，绝对数值不能直接与论文表格对齐，
> 此处仅作量级参照。

## 引用

```bibtex
@inproceedings{liu2025structured,
  title     = {Towards Improving Interpretability of Language Model Generation
               through a Structured Knowledge Discovery Approach},
  author    = {Liu, xxx and others},
  booktitle = {Proceedings of the ...},
  year      = {2025}
}
```
