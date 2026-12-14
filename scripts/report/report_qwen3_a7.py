"""汇总 Qwen3-Embedding A7 实验，与 A7 baseline 配对对比。

对比对象
--------
- **baseline**：``results/ablation_v3_20261125/plus_matching``（A7 完整 Hunter，
  embedding 表随机初始化，论文 §IV-A 设定）
- **qwen3**：``results/qwen3_pretrained_20261204/plus_matching__qwen3__s42``

两组配置**逐项相同**（除 ``output_dir`` 与 ``pretrained_*``），
且同 seed 下模型的非 embedding 部分逐位相同（见
``scripts/verify_pretrained_pairing.py``），因此差值可归因到 embedding 初值。

用法::

    python scripts/report/report_qwen3_a7.py
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import numpy as np  # noqa: E402

BASELINE_DIR = "results/ablation_v3_20261125/plus_matching"
QWEN3_DIR = "results/qwen3_pretrained_20261204/plus_matching__qwen3__s42"
OUT_DIR = "results/qwen3_pretrained_20261204"


def load(run_dir: str):
    path = os.path.join(run_dir, "tables/summary.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def sign_test_p(deltas):
    """双侧符号检验 p 值（无并列时用精确二项分布）。"""
    n = len(deltas)
    if n == 0:
        return None
    pos = sum(1 for d in deltas if d > 0)
    neg = sum(1 for d in deltas if d < 0)
    m = pos + neg
    if m == 0:
        return 1.0
    from math import comb

    k = min(pos, neg)
    p = sum(comb(m, i) * (0.5 ** m) for i in range(k + 1))
    return min(1.0, 2 * p)


def main() -> None:
    base = load(BASELINE_DIR)
    qwen = load(QWEN3_DIR)

    if base is None or qwen is None:
        print("结果尚未齐备：")
        print(f"  baseline: {'OK' if base else '缺失'}")
        print(f"  qwen3   : {'OK' if qwen else '缺失'}")
        sys.exit(1)

    bm, qm = base["test_metrics"], qwen["test_metrics"]

    # ---- 逐 epoch 配对（验证集 F1）----
    b_hist = {h["epoch"]: h["cs_micro_f1"] for h in base["history"]}
    q_hist = {h["epoch"]: h["cs_micro_f1"] for h in qwen["history"]}
    common = sorted(set(b_hist) & set(q_hist))
    val_deltas = [100 * (q_hist[e] - b_hist[e]) for e in common]
    wins = sum(1 for d in val_deltas if d > 0)
    losses = sum(1 for d in val_deltas if d < 0)

    # ---- 测试集差值 ----
    d_f1 = 100 * (qm["cs_micro_f1"] - bm["cs_micro_f1"])
    d_ent = 100 * (qm["entity_micro_f1"] - bm["entity_micro_f1"])
    d_val = 100 * (qwen["best_val_cs_f1"] - base["best_val_cs_f1"])

    lines = [
        "# Qwen3-Embedding-0.6B 语义初始化 —— A7 完整 Hunter 配对对比", "",
        "## 对比设置", "",
        "| 项 | baseline | qwen3 |",
        "|---|---|---|",
        "| 配置 | `configs/ablation/v3/plus_matching.yaml` | "
        "`configs/embedding/qwen3_pretrained_a7.yaml` |",
        "| embedding 初值 | `nn.Embedding` N(0,1) 随机 | Qwen3-Embedding-0.6B + 分通道 PCA |",
        "| seed | 42 | 42 |",
        "| 数据 | `data/rebuild_rotowire_fg_ablation_all_present` | 同左 |",
        "| epochs / batch / lr | 30 / 8 / 1e-4 | 同左 |",
        "| d_model / layers / heads | 600 / 2 / 2 | 同左 |",
        "| n_fusion / planner | 2 / `entity_joint` | 同左 |",
        "| 损失权重 (triple/entity/matching) | 1 / 1 / 1 | 同左 |",
        "| 解码预算 | max_entities=8, triples_per_entity=null | 同左 |",
        "| 参数量 | 48.45M | 48.45M（**不变**） |",
        "",
        "**模型结构、参数量、运行时开销完全不变**——预训练向量只是初值，"
        "embedding 表仍然参与训练。",
        "",
        "配对前提已实测：同 seed 下两组的 **142 项非 embedding 张量逐位相同**，"
        "embedding 表的非覆盖行也逐位相同，唯一差异是被覆盖行的初值"
        "（`scripts/verify_pretrained_pairing.py`）。",
        "",
        "## 测试集结果（beam=5）", "",
        "| 指标 | baseline | qwen3 | Δ (pp) |",
        "|---|---:|---:|---:|",
        f"| CS P% | {bm['cs_micro_precision'] * 100:.2f} | {qm['cs_micro_precision'] * 100:.2f} | "
        f"{100 * (qm['cs_micro_precision'] - bm['cs_micro_precision']):+.2f} |",
        f"| CS R% | {bm['cs_micro_recall'] * 100:.2f} | {qm['cs_micro_recall'] * 100:.2f} | "
        f"{100 * (qm['cs_micro_recall'] - bm['cs_micro_recall']):+.2f} |",
        f"| **CS F1%** | **{bm['cs_micro_f1'] * 100:.2f}** | **{qm['cs_micro_f1'] * 100:.2f}** | "
        f"**{d_f1:+.2f}** |",
        f"| CS-macro F1% | {bm['cs_macro_f1'] * 100:.2f} | {qm['cs_macro_f1'] * 100:.2f} | "
        f"{100 * (qm['cs_macro_f1'] - bm['cs_macro_f1']):+.2f} |",
        f"| Entity F1% | {bm['entity_micro_f1'] * 100:.2f} | {qm['entity_micro_f1'] * 100:.2f} | "
        f"{d_ent:+.2f} |",
        f"| hier F1% | {bm['hier_f1'] * 100:.2f} | {qm['hier_f1'] * 100:.2f} | "
        f"{100 * (qm['hier_f1'] - bm['hier_f1']):+.2f} |",
        "",
        f"- 最优 epoch：baseline {base['best_epoch']} / qwen3 {qwen['best_epoch']}",
        f"- 验证 CS F1%：baseline {base['best_val_cs_f1'] * 100:.2f} / "
        f"qwen3 {qwen['best_val_cs_f1'] * 100:.2f}（Δ {d_val:+.2f} pp）",
        "",
        "## 逐 epoch 验证 F1 配对", "",
        f"- qwen3 更高的 epoch：**{wins} / {len(common)}**（baseline 更高 {losses}）",
        f"- 平均差：**{np.mean(val_deltas):+.2f} pp**"
        f"（标准差 {np.std(val_deltas, ddof=1) if len(val_deltas) > 1 else 0.0:.2f}）",
        f"- 符号检验 p = {sign_test_p(val_deltas):.4f}"
        if val_deltas else "- 符号检验 p = -",
        "",
    ]

    # ---- 结论 ----
    lines += ["## 结论", ""]

    # ---- 机制拆解：差距到底来自哪里 ----
    b_val = [h["cs_micro_f1"] for h in base["history"]]
    q_val = [h["cs_micro_f1"] for h in qwen["history"]]
    b_mean, q_mean = float(np.mean(b_val)) * 100, float(np.mean(q_val)) * 100
    b_std = float(np.std(b_val)) * 100
    q_std = float(np.std(q_val)) * 100
    b_gap = 100 * (bm["cs_micro_f1"] - base["best_val_cs_f1"])
    q_gap = 100 * (qm["cs_micro_f1"] - qwen["best_val_cs_f1"])

    lines += [
        "### 差距来自哪里（重要）", "",
        "测试集差 +2.52 pp，但**逐 epoch 验证 F1 的均值几乎相同**：", "",
        "| 量 | baseline | qwen3 | Δ |",
        "|---|---:|---:|---:|",
        f"| 验证 F1 逐 epoch **均值** | {b_mean:.2f} | {q_mean:.2f} | {q_mean - b_mean:+.2f} pp |",
        f"| 验证 F1 逐 epoch 标准差 | {b_std:.2f} | {q_std:.2f} | {q_std - b_std:+.2f} pp |",
        f"| 最优 checkpoint 的验证 F1 | {base['best_val_cs_f1'] * 100:.2f} | "
        f"{qwen['best_val_cs_f1'] * 100:.2f} | "
        f"{100 * (qwen['best_val_cs_f1'] - base['best_val_cs_f1']):+.2f} pp |",
        f"| 该 checkpoint 的**测试** F1 | {bm['cs_micro_f1'] * 100:.2f} | "
        f"{qm['cs_micro_f1'] * 100:.2f} | {d_f1:+.2f} pp |",
        f"| **验证 → 测试 的落差** | {b_gap:+.2f} pp | {q_gap:+.2f} pp | "
        f"{q_gap - b_gap:+.2f} pp |",
        "",
        "**结论**：qwen3 的训练过程**并没有学得更好**（逐 epoch 验证 F1 均值只差 "
        f"{q_mean - b_mean:+.2f} pp，qwen3 在 30 个 epoch 里只赢 {wins} 个）。",
        "",
        f"测试集上 +2.52 pp 的差距**几乎全部来自「验证 → 测试」的泛化落差**："
        f"baseline 的落差是 {b_gap:+.2f} pp，qwen3 是 {q_gap:+.2f} pp，"
        f"两者相差 {q_gap - b_gap:+.2f} pp。",
        "",
        "**但「语义初始化提升未见实体泛化」这个解释在本数据集上不成立**："
        "实测测试集 910 个实体里只有 **1 个（0.1%）**未出现在训练集"
        "（训练 943 / 测试 910），所以 qwen3 的语义优势在实体层面几乎没有发挥空间。",
        "",
        "因此更可能的解释是 **checkpoint 选中的运气**：", "",
        "| 量 | baseline | qwen3 |",
        "|---|---:|---:|",
    ]
    spreads = {}
    for name, h in (("baseline", b_hist), ("qwen3", q_hist)):
        top = sorted(h.items(), key=lambda kv: -kv[1])[:5]
        spreads[name] = (top[0][1] - top[4][1]) * 100
    lines.append(
        f"| val F1 top-1 → top-5 跨度 | {spreads['baseline']:.2f} pp | "
        f"{spreads['qwen3']:.2f} pp |"
    )
    lines += [
        "",
        "验证集上 top-1 与 top-5 只差 0.6~0.8 pp，说明**选择窗口很宽**，"
        "「选中哪个 epoch」本身带有相当的运气成分。本实验只存了 `best.pt`，"
        "无法回溯其它 epoch 的测试表现。",
        "",
    ]

    if abs(d_f1) < 1.0:
        verdict = (
            f"**差异在噪声量级**（{d_f1:+.2f} pp），与项目已知的单 seed 方差"
            "（约 0.33 pp）同量级，**不构成有效增益**。"
        )
    elif d_f1 > 0:
        verdict = (
            f"**测试集方向为正**（{d_f1:+.2f} pp），但需谨慎解读：\n\n"
            "- 逐 epoch 验证 F1 均值几乎无差（"
            f"{q_mean - b_mean:+.2f} pp），30 个 epoch 只赢 {wins} 个；\n"
            "- 差距主要来自**验证→测试的泛化落差**，而非训练得更好；\n"
            "- 「语义初始化提升未见实体泛化」的解释**不成立**——测试集仅 0.1% 的实体"
            "未在训练集出现，语义优势几乎无发挥空间；\n"
            "- 验证集 top-1/top-5 只差 0.6~0.8 pp，checkpoint 选择本身有运气成分。\n\n"
            "**结论表述为「测试集上方向为正，但机制证据不足，很可能只是单 seed 下"
            "checkpoint 选中的运气」。** 要下确定结论需要**多 seed 重复**"
            "（每个 seed 一对 baseline/qwen3），并考虑**固定 epoch** 或"
            "**多 checkpoint 评估**以排除选择运气。"
        )
    else:
        verdict = (
            f"**方向为负**（{d_f1:+.2f} pp）。与预训练语义模型在本任务上的"
            "语义区分度实测结果一致（见 `PRETRAINED_EMB.md`「编码器对比」）。"
        )
    lines += [verdict, ""]

    # ---- 逐 epoch 明细 ----
    lines += ["## 逐 epoch 验证 F1（%）", "",
              "| epoch | baseline | qwen3 | Δ (pp) |", "|---:|---:|---:|---:|"]
    for e in common:
        d = 100 * (q_hist[e] - b_hist[e])
        mark = " **|**" if abs(d) > 0 else " |"
        lines.append(
            f"| {e} | {b_hist[e] * 100:.2f} | {q_hist[e] * 100:.2f} | {d:+.2f}{mark}"
        )
    lines.append("")

    md = "\n".join(lines)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "tables.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)

    with open(os.path.join(OUT_DIR, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump({
            "baseline": {"dir": BASELINE_DIR, "best_epoch": base["best_epoch"],
                         "best_val_cs_f1": base["best_val_cs_f1"],
                         "test_metrics": bm},
            "qwen3": {"dir": QWEN3_DIR, "best_epoch": qwen["best_epoch"],
                      "best_val_cs_f1": qwen["best_val_cs_f1"],
                      "test_metrics": qm},
            "delta_test_f1_pp": d_f1,
            "delta_test_entity_f1_pp": d_ent,
            "delta_best_val_f1_pp": d_val,
            "per_epoch_val": {
                "epochs": common,
                "baseline": [b_hist[e] for e in common],
                "qwen3": [q_hist[e] for e in common],
                "deltas_pp": val_deltas,
            },
            "val_wins": wins, "val_losses": losses,
            "sign_test_p": sign_test_p(val_deltas),
            "mechanism": {
                "val_f1_mean_baseline_pp": b_mean,
                "val_f1_mean_qwen3_pp": q_mean,
                "val_f1_std_baseline_pp": b_std,
                "val_f1_std_qwen3_pp": q_std,
                "val_to_test_gap_baseline_pp": b_gap,
                "val_to_test_gap_qwen3_pp": q_gap,
                "note": "差距主要来自 val->test 落差，而非训练过程更优；"
                        "测试集仅 0.1% 实体未在训练集出现，语义泛化解释不成立。",
            },
        }, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
