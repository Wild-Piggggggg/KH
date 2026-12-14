"""验证 RotoWire 解析器与 ground-truth content plan 的对齐。

检查两件事：
1. plan id -> src 记录的偏移量（实测应为 0，即 plan id 索引含前缀记录的原始序列）。
2. 解析后 Sample 的 gt_triple_idx 反解回 record_str，是否与官方
   ``*_content_plan_tks.txt`` 逐条完全一致。

用法:
    python scripts/verify_alignment.py --data-root data/rebuild_rotowire_fg_ablation_all_present --split valid
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

from skh.data.rotowire import DELIM, load_split, parse_records  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/rebuild_rotowire_fg_ablation_all_present")
    ap.add_argument("--split", default="valid")
    args = ap.parse_args()

    d = os.path.join(args.data_root, args.split)
    # 兼容两种布局：官方命名（src_<split>.norm.trim.ncp.txt）与本地重划分命名（src.txt）
    official_src = os.path.join(d, f"src_{args.split}.norm.trim.ncp.txt")
    official_plan = os.path.join(d, f"{args.split}_content_plan_ids.ncp.txt")
    if os.path.exists(official_src):
        src_path = official_src
        plan_path = official_plan
    else:
        src_path = os.path.join(d, "src.txt")
        plan_path = os.path.join(d, "plan_ids.txt")
    tks_path = os.path.join(d, f"{args.split}_content_plan_tks.txt")
    if not os.path.exists(tks_path):
        tks_path = os.path.join(d, "plan_tks.txt")

    with open(src_path, encoding="utf-8") as f:
        src_lines = [ln.rstrip("\n") for ln in f]
    with open(plan_path, encoding="utf-8") as f:
        plan_lines = [ln.strip() for ln in f]
    # token oracle 可能不存在（重建数据未随附）；缺失时跳过 token 相关校验
    has_tks = os.path.exists(tks_path)
    tks_lines = []
    if has_tks:
        with open(tks_path, encoding="utf-8") as f:
            tks_lines = [ln.rstrip("\n") for ln in f]
    else:
        print(f"[warn] 未找到 token oracle（{tks_path}），跳过 token 一致性校验")

    # ---- 1. 偏移量直方图 ----
    offsets = {}
    for i in range(len(src_lines)):
        line = src_lines[i].split()
        ids = [int(x) for x in plan_lines[i].split()]
        if not has_tks:
            offsets["no_oracle"] = offsets.get("no_oracle", 0) + 1
            continue
        tk = tks_lines[i].split()
        matched = False
        for off in range(0, 8):
            ok = True
            for j, pid in enumerate(ids):
                idx = pid - off
                if idx < 0 or idx >= len(line) or line[idx] != tk[j]:
                    ok = False
                    break
            if ok:
                offsets[off] = offsets.get(off, 0) + 1
                matched = True
                break
        if not matched:
            offsets["nomatch"] = offsets.get("nomatch", 0) + 1

    print(f"[offset] {args.split}: {offsets}")
    assert offsets.get("nomatch", 0) == 0, "存在无法匹配的样本"

    # ---- 2. 解析器反解校验 ----
    samples = load_split(args.data_root, args.split)
    if not has_tks:
        print("[parser] 无 token oracle，跳过反解校验")
        n_exact = n_partial = n_bad = 0
        bad_examples = []
    else:
        n_exact, n_partial, n_bad = 0, 0, 0
        bad_examples = []
        for s in samples:
            official = tks_lines[s.sample_id].split()
            ours = [s.triples[i].record_str for i in s.gt_triple_idx]
            if official == ours:
                n_exact += 1
            elif set(official) == set(ours):
                n_partial += 1
                if len(bad_examples) < 3:
                    bad_examples.append((s.sample_id, "ORDER", official[:3], ours[:3]))
            else:
                n_bad += 1
                if len(bad_examples) < 6:
                    bad_examples.append(
                        (s.sample_id, "SET", official[:3], ours[:3], len(official), len(ours))
                    )

    total = len(samples)
    print(f"[parser] {args.split}: total={total} exact={n_exact} set-equal(order differs)={n_partial} mismatch={n_bad}")
    for ex in bad_examples:
        print("   ", ex)

    # ---- 3. 统计信息 ----
    import statistics

    n_ent = [s.num_entities for s in samples]
    n_tri = [s.num_triples for s in samples]
    n_gt = [len(s.gt_triple_idx) for s in samples]
    n_gte = [len(s.gt_entity_idx) for s in samples]
    print(
        "[stats] entities/sample: mean={:.1f} min={} max={}".format(
            statistics.mean(n_ent), min(n_ent), max(n_ent)
        )
    )
    print(
        "[stats] triples/sample : mean={:.1f} min={} max={}".format(
            statistics.mean(n_tri), min(n_tri), max(n_tri)
        )
    )
    print(
        "[stats] gt triples    : mean={:.1f} min={} max={}".format(
            statistics.mean(n_gt), min(n_gt), max(n_gt)
        )
    )
    print(
        "[stats] gt entities   : mean={:.1f} min={} max={}".format(
            statistics.mean(n_gte), min(n_gte), max(n_gte)
        )
    )
    # 每个 gt 实体平均选中多少三元组
    ratios = [len(s.gt_triple_idx) / max(1, len(s.gt_entity_idx)) for s in samples]
    print("[stats] gt triples per gt entity: mean={:.2f}".format(statistics.mean(ratios)))


if __name__ == "__main__":
    main()
