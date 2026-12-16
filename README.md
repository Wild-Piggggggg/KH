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
│   ├── main/                   # 主实验配置（rotowire_main.yaml / rotowire_paperfix.yaml）
│   ├── ablation/v3/            # v3 七组消融（A1–A7）
│   ├── embedding/              # 预训练初始化 / PCA / raw 维度扩展
│   └── legacy/                 # 历史配置（仅供参考）
├── scripts/
│   ├── train.py                # 唯一训练 + 评测入口
│   ├── run/                    # 消融运行器
│   ├── eval/                   # 解码调参、最终评测、诊断
│   ├── data/                   # 数据构建、划分、对齐校验
│   ├── embedding/              # 预训练向量预计算、对比、配对校验
│   ├── report/                 # 结果汇总脚本
│   ├── watch/                  # 训练进度监控
│   ├── demo_two_paths.py       # 两阶段流水线演示
│   └── tests/                  # 自检 / 回归（test_*.py）
├── docs/
│   ├── EXPERIMENT_CONVENTIONS.md  # 实验命名与目录规范（必读）
│   ├── reproduction/           # 复现过程记录（PLAN / ABLATION / DECODE_FIX 等）
│   └── pretrained-embedding/   # 预训练初始化设计与结果
├── src/skh/
│   ├── data/                   # 数据 schema / collate / RotoWire 加载
│   ├── models/                 # embeddings / encoder / planner / hunter / pretrained_vectors
│   ├── losses.py               # 多任务损失
│   └── metrics/                # CS / Entity / Hierarchy 指标
└── results/                    # 训练输出（不提交）
```

> 目录与命名约定见 [`docs/EXPERIMENT_CONVENTIONS.md`](docs/EXPERIMENT_CONVENTIONS.md)。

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
> `scripts/data/prepare_rebuilt_ablation.py` 保留了视图的生成逻辑与审计方法，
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
python scripts/train.py --config configs/main/rotowire_paperfix.yaml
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
python scripts/eval/tune_decode.py --split valid --ckpt results/paperfix_20261215/rotowire_paperfix__s42/checkpoints/best.pt

# 2) 细搜 + 测试集最终评测
python scripts/eval/eval_final.py --ckpt results/paperfix_20261215/rotowire_paperfix__s42/checkpoints/best.pt --out results/paperfix_20261215/rotowire_paperfix__s42/tables/final_eval.json
```

## 自检

```bash
python scripts/tests/test_model.py
python scripts/tests/test_pretrained_vectors.py
python scripts/tests/test_ablation_configs.py
python scripts/tests/test_chain_configs.py
python scripts/tests/test_unconstrained_path.py
```

覆盖 mask 结构、Attention Fusion 数值、encoder 数值稳定性（NaN）、
端到端前向/解码、多任务损失、constrained 约束、GT 分组对齐。

后四个是专用检查：

- `test_pretrained_vectors.py` — 表面形式归一化、数值排除、PCA+白化尺度、
  缓存读写与四重失效校验、embedding 接线、端到端可训练性。
- `test_ablation_configs.py` — **消融行可比性检查**：确认 Table P 的
  `pretrained` 行与 `entity_aware_lg1` 行逐项一致（唯一差异是
  `pretrained_emb`），且 `--table all` 仍只跑原来的 6 行。这类 bug 不会
  报错，只会安静地给出不可比的数字，所以用机器检查兜住。
- `test_chain_configs.py` — **链式消融口径检查**：C1–C4（编码器链）必须与
  v3 A1–A4 同为 `triple_only`，相邻两行只差一个组件，且任何启用层级
  planner 的行都保留 `w_entity=1`。
- `test_unconstrained_path.py` — **unconstrained 推理语义**：三元组必须在
  全候选池上解码，不得调用实体分组/硬约束，实体上限与每实体 top-k 不得
  影响三元组输出。

## 可选：预训练语义初始化

论文 §IV-A 明确 embedding "from randomly initialized states"，默认配置
（`configs/main/rotowire_main.yaml` 与 `configs/main/rotowire_paperfix.yaml`）严格遵循这一点。

作为**扩展实验**，可以用预训练语言模型编码词表，作为 embedding 表的
**初值**（表本身仍然参与训练，模型结构与运行时开销均不变）：

```bash
# 1) 离线预计算并缓存（可选，train.py 会在缓存缺失时自动重建）
python scripts/embedding/precompute_pretrained_vectors.py \
    --model sentence-transformers/all-mpnet-base-v2

# 2) 训练
python scripts/train.py --config configs/legacy/rotowire_pretrained.yaml
```

也可以换用 **Qwen3-Embedding-0.6B**（decoder-only，1024 维）：

```bash
# 模型已拉取到本地 /home/pengzegao/models/Qwen3-Embedding-0.6B
python scripts/embedding/precompute_pretrained_vectors.py \
    --model /home/pengzegao/models/Qwen3-Embedding-0.6B \
    --dtype bfloat16

python scripts/train.py --config configs/legacy/rotowire_qwen3_pretrained.yaml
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
python scripts/run/run_ablation.py --table P --gpus 0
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

## 当前结果（修正后口径）

> 当前有效结果均为论文一致性修正后、train-only 词表（vocab 1233）、seed 42。
> 旧构建配置/脚本与旧实验结果已清理，历史数值只在归档中保留。

主实验：`configs/main/rotowire_paperfix.yaml` →
`results/paperfix_20261215/rotowire_paperfix__s42/`。

| split | 配置 | CS P% | CS R% | CS F1% | Entity F1% |
|---|---|---:|---:|---:|---:|
| valid | beam5, maxE=10, tpe=4 | 58.04 | 59.08 | **58.55** | 78.69 |
| test  | beam5, maxE=10, tpe=4 | 57.08 | 57.96 | **57.52** | 77.78 |

修正后链式消融（C1–C7，口径见 `docs/reports/CHAIN_ABLATION_EMBEDDING_20261215.md` §1）：
`results/ablation/paperfix_chain_20261216/<配置>__s42/`。

| 链 | 累计变化 | planner | test CS F1% |
|---|---|---|---:|
| C1 | 纯 Transformer 基线 | triple_only | 53.64 |
| C2 | + 实体感知局部掩码 | triple_only | 53.47 |
| C3 | + 1 层 LG 融合 | triple_only | 53.70 |
| C4 | + 2 层 LG 融合 | triple_only | 53.57 |
| C5 | + constrained planner + L_e | constrained | 57.00 |
| C6 | + 匹配损失（完整模型） | constrained | 57.45 |
| C7 | 改用 unconstrained 全局指针 | unconstrained | 54.84 |

> 以上均为单 seed；编码器组件的 ±0.2 pp 差异不可区分，层级路径约 +3.4 pp
> 为方向性增益。论文 Table VI 参考值 57.25；测试明细见各 run 的
> `tables/summary.json`。解码结构性缺陷及修复过程见
> `docs/reproduction/PAPER_CONSISTENCY_AUDIT_20261215.md`。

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
