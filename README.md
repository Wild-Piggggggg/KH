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
│   └── rotowire_local.yaml       # 训练配置
├── scripts/
│   ├── build_src_from_raw.py    # 从原始 RotoWire 构建 src/tgt
│   ├── split_valid.py           # 划分 train/val/test
│   ├── train.py                 # 训练 + 评测主入口
│   ├── run_ablation.py          # 消融实验（Table V / VI）
│   ├── eval_final.py            # 解码超参细搜 + 测试集最终评测
│   ├── tune_decode.py           # 验证集上网格搜索解码超参
│   ├── diag_decode_budget.py    # 解码策略诊断对比
│   ├── test_model.py            # 单元自检（29 项）
│   ├── verify_alignment.py     # 数据对齐校验
│   └── validate_generator.py    # 生成结果校验
├── src/skh/
│   ├── data/                    # 数据 schema / collate / RotoWire 加载
│   ├── models/
│   │   ├── embeddings.py        # 数值三元组嵌入
│   │   ├── encoder.py           # Local-Global Encoder + Attention Fusion
│   │   ├── planner.py           # 分层知识规划器（实体/三元组指针）
│   │   └── hunter.py            # Structured Knowledge Hunter 主体
│   ├── losses.py                # 多任务损失
│   └── metrics/
│       └── content_selection.py # CS / Entity / Hierarchy 指标
├── DECODE_FIX.md                # 解码逻辑修复记录
└── PLAN.md                      # 实现计划
```

## 环境准备

```bash
pip install -r requirements.txt
```

需要 PyTorch（>=2.0）与一张 GPU（训练用）。

## 数据准备

数据集与模型权重**不包含在仓库中**，需自行准备：

1. 从 RotoWire-FG 原始数据构建 `src` / `tgt`：

   ```bash
   python scripts/build_src_from_raw.py --raw-dir <原始数据目录> --out-dir data/local
   ```

2. 划分 train/val/test：

   ```bash
   python scripts/split_valid.py --data-dir data/local --out-dir data/local
   ```

## 训练

```bash
python scripts/train.py --config configs/rotowire_local.yaml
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
python scripts/eval_final.py --ckpt results/run_main/checkpoints/best.pt
```

## 自检

```bash
python scripts/test_model.py
```

覆盖 mask 结构、Attention Fusion 数值、encoder 数值稳定性（NaN）、
端到端前向/解码、多任务损失、constrained 约束、GT 分组对齐。

## 当前结果

在本地划分（train/val/test = 900/112/113，由官方 valid split 顺序重划分）
上，checkpoint `epoch=10` 的测试集结果：

| | CS Precision | CS Recall | CS F1 | Entity F1 | Hierarchy F1 |
|---|---|---|---|---|---|
| 修复解码前 | 77.40 | 14.95 | 25.06 | 73.65 | 93.93 |
| **修复解码后** | **63.54** | **55.98** | **59.52** | 76.00 | 86.91 |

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
