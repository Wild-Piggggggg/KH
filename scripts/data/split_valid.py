"""用官方 valid split 重划分本地 train/val/test。

⚠️ **状态（2026-12-04）**：其产物 ``data/local`` 已删除，本脚本默认路径已失效。
   保留脚本是为了留存「小数据集」这一历史实验的**构造方法**（顺序切分 + 格式
   兼容官方 ``new_ncpcc``），供需要复现早期实验时使用。
   当前唯一数据集是 ``data/rebuild_rotowire_fg_ablation_all_present``
   （官方 train/valid/test 划分，5162/1125/1119），不需要重划分。

背景
----
Wang (2019) ``new_ncpcc`` 预处理产物中，官方 train / test split 的
``src_<split>.norm.trim.ncp.txt`` 缺失（Google Drive 上没有），而 valid split
的文件完整且已被 ``scripts/verify_alignment.py`` 验证为 **1125/1125 逐条精确
匹配**官方 content plan。

因此本项目先在 valid split 内部重划分出本地 train/val/test：

    官方 valid (1125)  ->  local_train (900) / local_val (112) / local_test (113)

划分按**原始行号顺序**切分（不打乱），理由：
- valid split 内部是按时间顺序排列的 NBA 赛季，顺序切分能避免
  同一场比赛/相邻比赛的泄漏；
- 保持可复现（不依赖随机种子）。

划分比例取 ~80/10/10，与论文 RotoWire-FG 的 5232/1125/1119（83/9/8）接近。

产物
----
``data/local/``
    ├── train/  src.txt  plan_ids.txt  plan_tks.txt  tgt.txt  ptrs.txt
    ├── val/    （同上）
    └── test/   （同上）

各文件格式与官方 ``new_ncpcc`` 保持一致，因此 ``skh.data.rotowire.load_split``
可以直接读取 ``data/local``。

用法
----
    python scripts/split_valid.py --data-root <含官方 valid 布局的目录> --out-root data/local
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from typing import Dict, List, Tuple


def _read_lines(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [ln.rstrip("\n") for ln in f]


def _write_lines(path: str, lines: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln + "\n")


def split_ratios(n: int, ratios: Tuple[float, float, float]) -> Dict[str, List[int]]:
    """按给定比例把 [0, n) 切成 train/val/test 三段（顺序切分，不打乱）。"""
    total = sum(ratios)
    n_train = int(round(n * ratios[0] / total))
    n_val = int(round(n * ratios[1] / total))
    # 剩下的全部给 test，避免舍入误差丢样本
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    return {
        "train": list(range(0, n_train)),
        "val": list(range(n_train, n_train + n_val)),
        "test": list(range(n_train + n_val, n)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/rebuild_rotowire_fg_ablation_all_present", help="官方数据根目录")
    ap.add_argument("--out-root", default="data/local", help="本地重划分输出目录")
    ap.add_argument("--source-split", default="valid", help="用于重划分的官方 split")
    ap.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        default=(0.8, 0.1, 0.1),
        help="train/val/test 比例",
    )
    ap.add_argument("--seed", type=int, default=42, help="保留参数：顺序切分不依赖种子")
    args = ap.parse_args()

    src_dir = os.path.join(args.data_root, args.source_split)
    s = args.source_split

    src_lines = _read_lines(os.path.join(src_dir, f"src_{s}.norm.trim.ncp.txt"))
    plan_lines = _read_lines(os.path.join(src_dir, f"{s}_content_plan_ids.ncp.txt"))
    plan_tks_lines = _read_lines(os.path.join(src_dir, f"{s}_content_plan_tks.txt"))
    tgt_lines = _read_lines(os.path.join(src_dir, f"tgt_{s}.norm.filter.mwe.trim.txt"))
    ptrs_lines = _read_lines(os.path.join(src_dir, f"{s}_ptrs.txt"))

    n = len(src_lines)
    assert n == len(plan_lines) == len(plan_tks_lines) == len(tgt_lines) == len(ptrs_lines), (
        f"官方 {s} 各文件行数不一致: "
        f"src={len(src_lines)} plan={len(plan_lines)} tks={len(plan_tks_lines)} "
        f"tgt={len(tgt_lines)} ptrs={len(ptrs_lines)}"
    )
    print(f"[split] 源 {args.data_root}/{s}: {n} 条样本")

    # 顺序切分（不打乱）；--seed 仅用于校验顺序切分的确定性
    random.seed(args.seed)
    parts = split_ratios(n, tuple(args.ratios))

    for name, idxs in parts.items():
        d = os.path.join(args.out_root, name)
        _write_lines(os.path.join(d, "src.txt"), [src_lines[i] for i in idxs])
        _write_lines(os.path.join(d, "plan_ids.txt"), [plan_lines[i] for i in idxs])
        _write_lines(os.path.join(d, "plan_tks.txt"), [plan_tks_lines[i] for i in idxs])
        _write_lines(os.path.join(d, "tgt.txt"), [tgt_lines[i] for i in idxs])
        _write_lines(os.path.join(d, "ptrs.txt"), [ptrs_lines[i] for i in idxs])
        print(f"[split] {name:5s}: {len(idxs):5d} 条 -> {d}")

    # ---- 切分后自检：能否被 load_split 正确解析，且 plan 精确匹配 ----
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
    from skh.data.rotowire import load_split  # noqa: E402

    print("\n[check] 解析自检 ...")
    ok = True
    for name in parts:
        samples = load_split(args.out_root, name, limit=None)
        # 逐条比对：解析出的 gt 三元组 record_str 应与官方 plan_tks 完全一致
        tks = _read_lines(os.path.join(args.out_root, name, "plan_tks.txt"))
        n_exact = 0
        for smp, tk_line in zip(samples, tks):
            ours = [smp.triples[i].record_str for i in smp.gt_triple_idx]
            if ours == tk_line.split():
                n_exact += 1
        total = len(samples)
        flag = "OK " if n_exact == total else "FAIL"
        if n_exact != total:
            ok = False
        print(f"[check] {flag} {name:5s}: plan 精确匹配 {n_exact}/{total}")

    print("\n[split] 完成" + ("" if ok else "  ⚠️ 存在不匹配，请检查"))


if __name__ == "__main__":
    main()
