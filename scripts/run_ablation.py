"""消融实验：复现论文 Table V 与 Table VI。

**Table V（编码器消融）** —— 目标 CS F1%：

    | 配置                                    | P%   | R%   | F1%  |
    |----------------------------------------|------|------|------|
    | Plain Transformer Encoder              | 43.68| 61.41| 51.11|
    | + Entity-Aware                         | 45.38| 62.95| 52.71|
    | + Entity-Aware + 1 LG fusion          | 46.53| 64.10| 54.07|
    | + Entity-Aware + 2 LG fusion          | 46.88| 65.07| 54.49|

**Table VI（损失消融）** —— 目标 CS F1%：

    | 配置                              | P%   | R%   | F1%  |
    |-----------------------------------|------|------|------|
    | Only Triple Loss                  | 46.88| 65.07| 54.49|
    | + Entity Loss                     | 49.22| 68.24| 57.03|
    | + Entity Loss + Matching Loss     | 50.16| 71.61| 57.25|

对应到本实现：
    - Plain Transformer Encoder  = ``--no-entity-aware --n-fusion 0``
      （local 分支也用全 0 mask，且不做融合）
    - + Entity-Aware             = ``--no-entity-aware --n-fusion 0`` 之外，
      用 ``entity_aware=True, n_fusion=0``
    - + 1 / 2 LG fusion          = ``entity_aware=True, n_fusion=1 / 2``
    - Only Triple Loss           = ``--w-entity 0 --w-matching 0``
    - + Entity Loss              = ``--w-entity 1 --w-matching 0``
    - + Entity + Matching        = ``--w-entity 1 --w-matching 1``

用法::

    # 只跑 Table V（4 个配置）
    python scripts/run_ablation.py --table V

    # 只跑 Table VI（3 个配置）
    python scripts/run_ablation.py --table VI

    # 全跑
    python scripts/run_ablation.py --table all
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_SCRIPT = os.path.join(ROOT, "scripts", "train.py")


# ---- 论文目标值 ----
PAPER_TABLE_V = {
    "plain":            {"p": 43.68, "r": 61.41, "f1": 51.11},
    "entity_aware":     {"p": 45.38, "r": 62.95, "f1": 52.71},
    "entity_aware_lg1": {"p": 46.53, "r": 64.10, "f1": 54.07},
    "entity_aware_lg2": {"p": 46.88, "r": 65.07, "f1": 54.49},
}

PAPER_TABLE_VI = {
    "only_triple":  {"p": 46.88, "r": 65.07, "f1": 54.49},
    "plus_entity":  {"p": 49.22, "r": 68.24, "f1": 57.03},
    "plus_matching": {"p": 50.16, "r": 71.61, "f1": 57.25},
}


# ---- 每个消融配置的命令行覆盖 ----
ABLATIONS: Dict[str, Dict[str, object]] = {
    # --- Table V: 编码器 ---
    "plain": dict(
        table="V", label="Plain Transformer Encoder",
        args=["--no-entity-aware", "--n-fusion", "0"],
    ),
    "entity_aware": dict(
        table="V", label="+ Entity-Aware",
        args=["--entity-aware", "--n-fusion", "0"],
    ),
    "entity_aware_lg1": dict(
        table="V", label="+ Entity-Aware + 1 LG fusion",
        args=["--entity-aware", "--n-fusion", "1"],
    ),
    "entity_aware_lg2": dict(
        table="V", label="+ Entity-Aware + 2 LG fusion",
        args=["--entity-aware", "--n-fusion", "2"],
    ),
    # --- Table VI: 损失 ---
    "only_triple": dict(
        table="VI", label="Only Triple Loss",
        args=["--w-triple", "1", "--w-entity", "0", "--w-matching", "0"],
    ),
    "plus_entity": dict(
        table="VI", label="+ Entity Loss",
        args=["--w-triple", "1", "--w-entity", "1", "--w-matching", "0"],
    ),
    "plus_matching": dict(
        table="VI", label="+ Entity Loss + Matching Loss",
        args=["--w-triple", "1", "--w-entity", "1", "--w-matching", "1"],
    ),
}


def run_one(key: str, spec: Dict[str, object], base_args: List[str]) -> dict:
    """跑一个消融配置，返回结果 dict。"""
    out_dir = os.path.join("results", "ablation", key)
    cmd = [
        sys.executable, TRAIN_SCRIPT,
        "--output-dir", out_dir,
        *base_args,
        *spec["args"],
    ]
    print(f"\n{'=' * 78}\n[ablation] {key} ({spec['label']})\n[ablation] {' '.join(cmd)}\n{'=' * 78}")
    proc = subprocess.run(cmd, cwd=ROOT)
    if proc.returncode != 0:
        return {"key": key, "label": spec["label"], "error": f"exit {proc.returncode}"}

    summary_path = os.path.join(ROOT, out_dir, "tables", "summary.json")
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    m = summary["test_metrics"]
    return {
        "key": key,
        "label": spec["label"],
        "table": spec["table"],
        "best_epoch": summary["best_epoch"],
        "val_cs_f1": summary["best_val_cs_f1"],
        "test_p": m["cs_micro_precision"],
        "test_r": m["cs_micro_recall"],
        "test_f1": m["cs_micro_f1"],
        "test_f1_macro": m["cs_macro_f1"],
        "entity_f1": m["entity_micro_f1"],
        "hier_f1": m["hier_f1"],
    }


def format_table(results: List[dict], table: str) -> str:
    """生成论文风格的对比表。"""
    paper = PAPER_TABLE_V if table == "V" else PAPER_TABLE_VI
    lines = []
    lines.append("")
    lines.append(f"### Table {table} — {'编码器消融' if table == 'V' else '损失函数消融'}")
    lines.append("")
    lines.append("| 配置 | P% (ours) | R% (ours) | F1% (ours) | F1% (paper) | Δ F1 |")
    lines.append("|---|---|---|---|---|---|")
    for r in results:
        if r.get("table") != table:
            continue
        pv = paper.get(r["key"])
        pf1 = f"{pv['f1']:.2f}" if pv else "-"
        delta = f"{r['test_f1'] * 100 - pv['f1']:+.2f}" if pv else "-"
        lines.append(
            f"| {r['label']} | {r['test_p'] * 100:.2f} | {r['test_r'] * 100:.2f} | "
            f"**{r['test_f1'] * 100:.2f}** | {pf1} | {delta} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="all", choices=["V", "VI", "all"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--beam-size", type=int, default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default="results/ablation/summary.json")
    ap.add_argument("--only", nargs="*", default=None, help="只跑指定的配置 key")
    args = ap.parse_args()

    base_args: List[str] = []
    for flag, val in [
        ("--epochs", args.epochs),
        ("--batch-size", args.batch_size),
        ("--d-model", args.d_model),
        ("--seed", args.seed),
        ("--beam-size", args.beam_size),
        ("--data-root", args.data_root),
    ]:
        if val is not None:
            base_args += [flag, str(val)]

    keys = list(ABLATIONS.keys())
    if args.only:
        keys = [k for k in keys if k in args.only]
    elif args.table != "all":
        keys = [k for k in keys if ABLATIONS[k]["table"] == args.table]

    print(f"[ablation] 将跑 {len(keys)} 个配置: {keys}")

    results: List[dict] = []
    for key in keys:
        res = run_one(key, ABLATIONS[key], base_args)
        results.append(res)
        if "error" in res:
            print(f"[ablation] {key} 失败: {res['error']}")

    out_path = os.path.join(ROOT, args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n[ablation] 结果 -> {out_path}")

    for table in ("V", "VI"):
        subset = [r for r in results if r.get("table") == table]
        if subset:
            print(format_table(subset, table))

    # 同时写一个 markdown 表，方便贴进 README
    md_path = os.path.join(ROOT, "results", "ablation", "tables.md")
    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# 消融实验结果\n\n")
        for table in ("V", "VI"):
            subset = [r for r in results if r.get("table") == table]
            if subset:
                f.write(format_table(subset, table))
    print(f"[ablation] markdown -> {md_path}")


if __name__ == "__main__":
    main()
