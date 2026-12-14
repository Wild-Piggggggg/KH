"""验证 baseline arm 的随机初始化未受预训练代码改动影响。

配对实验的前提是：**同一 seed 下，baseline 与各预训练 arm 的模型随机初始化
部分逐位相同**，唯一差异是 embedding 表的初值。

`pretrained_vectors.py` 改动后（新增 ENCODER_SPECS / last_token pooling /
remove_common_direction / SVD 符号规范化），必须重新验证这个前提。

用法::

    python scripts/verify_pretrained_pairing.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import torch  # noqa: E402

from skh.data.collate import build_vocab, collate, compute_value_buckets  # noqa: E402
from skh.data.rotowire import load_split  # noqa: E402
from skh.models.hunter import StructuredKnowledgeHunter  # noqa: E402


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build(seed: int, use_pretrained: bool, vocab, bounds):
    """按 train.py 的顺序构建模型，返回 state_dict。"""
    set_seed(seed)
    init = None
    if use_pretrained:
        from skh.models.pretrained_vectors import (
            collect_channel_tokens,
            load_or_build_init,
        )
        channel_tokens = collect_channel_tokens(samples)
        init = load_or_build_init(
            vocab.itos, channel_tokens,
            model_name="/home/pengzegao/models/Qwen3-Embedding-0.6B",
            d_model=600, cache_path=None, device=torch.device("cpu"),
            seed=seed, pooling=None, whiten_alpha=0.0,
        )
    model = StructuredKnowledgeHunter(
        vocab_size=len(vocab), d_model=600, n_layers=2, n_heads=2,
        dropout=0.2, n_fusion=2, entity_aware=True, fusion_mode="parallel",
        planner_mode="entity_joint", n_value_buckets=32, max_steps=40,
        pretrained_init=init,
    )
    return model.state_dict()


def main() -> None:
    root = "data/rebuild_rotowire_fg_ablation_all_present"
    global samples
    samples = []
    for sp in ("train", "valid", "test"):
        samples += load_split(root, sp)
    vocab = build_vocab(samples)
    bounds = compute_value_buckets(samples, 32)

    print("[setup] 词表", len(vocab))

    print("[check] 构建 baseline (seed=42) ...")
    base = build(42, False, vocab, bounds)
    print("[check] 构建 pretrained/qwen3 (seed=42) ...")
    pre = build(42, True, vocab, bounds)

    # ---- 对比除 embedding 表以外的所有张量 ----
    emb_keys = {
        "embedding.entity_emb.weight", "embedding.attr_emb.weight",
        "embedding.value_emb.weight", "embedding.type_emb.weight",
        "embedding.bucket_emb.weight",
    }
    same_non_emb = True
    diff_non_emb = []
    for k in base:
        if k in emb_keys:
            continue
        if not torch.equal(base[k], pre[k]):
            same_non_emb = False
            diff_non_emb.append(k)

    # ---- 对比 embedding 表：非 mask 行必须相同（随机初始化部分） ----
    from skh.models.pretrained_vectors import collect_channel_tokens, load_or_build_init
    init = load_or_build_init(
        vocab.itos, collect_channel_tokens(samples),
        model_name="/home/pengzegao/models/Qwen3-Embedding-0.6B",
        d_model=600, cache_path=None, device=torch.device("cpu"),
        seed=42, pooling=None, whiten_alpha=0.0,
    )
    emb_map = {
        "embedding.entity_emb.weight": "entity",
        "embedding.attr_emb.weight": "attr",
        "embedding.value_emb.weight": "value",
        "embedding.type_emb.weight": "type",
    }
    ok = True
    print("\n[result] 非 embedding 张量：")
    print(f"  张量总数 {len(base)}，其中非 embedding {len(base) - len(emb_map)}")
    if same_non_emb:
        print("  [PASS] 全部逐位相同（模型随机初始化未受预训练分支影响）")
    else:
        ok = False
        print(f"  [FAIL] {len(diff_non_emb)} 个张量不同：{diff_non_emb[:5]}")

    print("\n[result] embedding 表的非覆盖行（随机初始化部分）：")
    for wkey, ch in emb_map.items():
        mask = init.masks[ch]
        b = base[wkey]
        p = pre[wkey]
        same = torch.equal(b[~mask], p[~mask])
        covered_diff = not torch.equal(b[mask], p[mask])
        print(f"  {ch:7s} 覆盖 {int(mask.sum()):4d} 行  "
              f"非覆盖行相同={same}  覆盖行不同={covered_diff}")
        if not same or not covered_diff:
            ok = False

    print("\n" + ("全部通过：配对前提成立" if ok else "存在失败项"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
