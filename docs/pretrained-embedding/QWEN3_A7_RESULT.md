# Qwen3-Embedding-0.6B 语义初始化 —— A7 完整 Hunter 实验记录

> 日期：2026-12-04　　环境：`/home/pengzegao/anaconda3/envs/HW/bin/python`　　GPU：0
>
> 结果表：`results/qwen3_pretrained_20261204/tables.md`
> 汇总脚本：`scripts/report/report_qwen3_a7.py`　　配置：`configs/embedding/qwen3_pretrained_a7.yaml`

## 一句话结论

测试集 CS F1 从 **54.41% → 56.92%（+2.52 pp）**，但**逐 epoch 验证 F1 的均值几乎没变**
（+0.10 pp，30 个 epoch 只赢 13 个），差距几乎全部来自 **验证→测试的泛化落差**，
而非训练得更好。**这个 +2.52 pp 很可能只是单 seed 下 checkpoint 选中的运气**，
需要多 seed 重复才能确证。

---

## 实验设置

「完整版」取 v3 消融里的 **A7 = plus_matching**（完整 Hunter：
`entity_aware` + 2 层 LG fusion + Triple/Entity/Matching 三种损失）。

配置 `configs/embedding/qwen3_pretrained_a7.yaml` 与
`configs/ablation/v3/plus_matching.yaml` **逐项相同**，
唯一差异是 embedding 表初值来源 + `output_dir`（已用脚本校验）。

| 项 | baseline | qwen3 |
|---|---|---|
| embedding 初值 | `nn.Embedding` N(0,1) 随机 | Qwen3-Embedding-0.6B → 分通道 PCA |
| seed | 42 | 42 |
| epochs / batch / lr | 30 / 8 / 1e-4 | 同左 |
| d_model / layers / heads / fusion | 600 / 2 / 2 / 2 | 同左 |
| planner | `entity_joint` | 同左 |
| 损失权重 (triple/entity/matching) | 1 / 1 / 1 | 同左 |
| max_entities / triples_per_entity | 8 / null | 同左 |
| 参数量 | 48.45M | **48.45M（不变）** |

模型结构、参数量、运行时开销完全不变——预训练向量只是**初值**，embedding 表仍参与训练。

### 配对前提已实测验证

`scripts/verify_pretrained_pairing.py` 重新验证了（因为
`pretrained_vectors.py` 在 v3 实验之后改过）：

- **142 项非 embedding 张量逐位相同**；
- embedding 表内**未被覆盖的行（随机初始化部分）逐位相同**，仅被覆盖行不同。

所以 Δ 可以干净地归因到 embedding 初值这一个变量。

---

## 结果

### 测试集（beam=5）

| 指标 | baseline | qwen3 | Δ (pp) |
|---|---:|---:|---:|
| CS P% | 54.00 | 56.49 | +2.50 |
| CS R% | 54.82 | 57.36 | +2.54 |
| **CS F1%** | **54.41** | **56.92** | **+2.52** |
| CS-macro F1% | 53.16 | 55.80 | +2.64 |
| Entity F1% | 76.85 | 77.65 | +0.79 |
| hier F1% | 77.87 | 81.25 | +3.37 |

最优 epoch：baseline **17** / qwen3 **8**。

### 差距来自哪里（关键）

| 量 | baseline | qwen3 | Δ |
|---|---:|---:|---:|
| 验证 F1 逐 epoch **均值** | 52.25 | 52.35 | **+0.10 pp** |
| 验证 F1 逐 epoch 标准差 | 1.91 | 1.60 | −0.31 pp |
| 最优 ckpt 的验证 F1 | 54.26 | 54.50 | +0.24 pp |
| 最优 ckpt 的**测试** F1 | 54.41 | 56.92 | **+2.52 pp** |
| **验证 → 测试 落差** | +0.15 pp | **+2.43 pp** | +2.28 pp |

三条推论：

1. **qwen3 没有训得更好**——逐 epoch 验证 F1 均值只差 +0.10 pp，30 个 epoch 只赢 13 个
   （符号检验 p = 0.5847）。
2. 测试集 +2.52 pp 几乎全部来自 **验证→测试的落差**（+0.15 → +2.43 pp）。
3. **「语义初始化提升未见实体泛化」这个解释不成立**：实测测试集 910 个实体里只有
   **1 个（0.1%）**未在训练集出现（训练 943 / 测试 910），语义优势几乎没有发挥空间。

### 为什么怀疑是 checkpoint 运气

验证集上 top-1 与 top-5 的 F1 只差 **0.60 pp（baseline）/ 0.76 pp（qwen3）**——
选择窗口很宽，「选中哪个 epoch」本身就带运气成分。而两组恰好选中了不同的 epoch
（17 vs 8），且 qwen3 选中的那个（ep8，val 54.50）在验证集上只比 baseline 的最优
（ep17，val 54.26）高 0.24 pp，测试集却高 2.52 pp。

本实验只保存了 `best.pt`，无法回溯其它 epoch 的测试表现来直接验证这一点。

---

## 判定

**测试集方向为正（+2.52 pp），但机制证据不足，不能宣称有效增益。**

理由：训练过程指标（逐 epoch 验证 F1 均值）几乎无差；语义泛化解释被数据否定
（0.1% 未见实体）；唯一剩下的机制就是 checkpoint 选择运气，而项目已知单 seed
方差约 0.33 pp，本次差值 2.52 pp 远超这个量级，但**恰恰因为差距集中在一个
checkpoint 上**而无法排除选择效应。

### 要下确定结论，需要

1. **多 seed 重复**：每个 seed 跑一对 baseline/qwen3（如 42/43/44 → 6 次训练），
   用配对差值做符号检验（n=6 才够 p<0.05）。
2. **固定 epoch 评估**（例如都在 ep17 / ep30 评估）绕开 checkpoint 选择。
3. 或者**保存并评估多个 checkpoint**（top-5 全部评测试集），把选择效应显式估计出来。

第 2、3 条其实比第 1 条更划算：**单次训练就能拿到 ep 全部 30 个 checkpoint 的测试表现**，
直接看「同等 epoch 下 qwen3 是否稳定更优」，而不必重复训练。

---

## 附：本次涉及的工程改动

| 文件 | 内容 |
|---|---|
| `configs/embedding/qwen3_pretrained_a7.yaml` | A7 + qwen3 配置（相对 baseline 仅改 `output_dir` + `pretrained_*`） |
| `scripts/verify_pretrained_pairing.py` | 重新验证配对前提（142 项张量逐位比较） |
| `scripts/report/report_qwen3_a7.py` | 生成对比报告 + `tables.md` / `comparison.json` |
| `scripts/watch_qwen3_a7.sh` | 训练进度监控 |

产物：`results/qwen3_pretrained_20261204/`
- `plus_matching__qwen3__s42/`（完整训练目录，含 `logs/train.log`、`checkpoints/best.pt`、`tables/summary.json`）
- `tables.md`、`comparison.json`
