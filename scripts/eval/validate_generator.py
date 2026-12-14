"""用官方 valid split 校验 src 生成器。

做法：
1. 从原始 RotoWire parquet 逐条生成 src 行；
2. 通过 src 行内容（球队名 + 关键记录）建立索引，与官方 src 行做匹配；
3. 报告精确匹配率与首个差异点。

若匹配率接近 100%，说明生成逻辑可信，可用于重建缺失的 train src。
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from skh.data.rotowire_build import DELIM, build_src_line  # noqa: E402


def signature(line: str) -> str:
    """用球队名 + 摘要无关的稳定字段作为 src 行签名。"""
    recs = line.split()
    teams = []
    for r in recs:
        parts = r.split(DELIM)
        if len(parts) == 4 and parts[2].startswith("TEAM"):
            teams.append((parts[2], parts[3], parts[1]))
    return "|".join(f"{a}:{b}:{c}" for a, b, c in teams[:2]) + f"#{len(recs)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--reference-src", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import pandas as pd

    df = pd.read_parquet(args.raw)
    if args.limit:
        df = df.head(args.limit)

    print(f"[gen] {len(df)} raw games")

    ref_lines = [ln.rstrip("\n") for ln in open(args.reference_src, encoding="utf-8")]
    ref_index = {}
    for i, ln in enumerate(ref_lines):
        ref_index.setdefault(signature(ln), []).append(i)

    exact = 0
    matched = 0
    diff_examples = []
    unmatched = 0

    for i in range(len(df)):
        row = df.iloc[i]
        entry = {c: row[c] for c in df.columns}
        gen = build_src_line(entry)
        sig = signature(gen)
        candidates = ref_index.get(sig)
        if not candidates:
            unmatched += 1
            continue
        matched += 1
        # 取第一个未使用的候选
        for ci in candidates:
            if ref_lines[ci] == gen:
                exact += 1
                break
        else:
            if len(diff_examples) < 3:
                r = ref_lines[candidates[0]]
                rr, gr = r.split(), gen.split()
                first = next((k for k in range(min(len(rr), len(gr))) if rr[k] != gr[k]), None)
                diff_examples.append((i, len(rr), len(gr), first, rr[first] if first is not None else None,
                                      gr[first] if first is not None else None))

    print(f"[match] matched={matched} exact={exact} unmatched={unmatched} / {len(df)}")
    for ex in diff_examples:
        print("   diff:", ex)


if __name__ == "__main__":
    main()
