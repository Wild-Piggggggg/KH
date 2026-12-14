"""对比不同预训练编码器的语义保留能力（临时诊断脚本）。

对每个编码器：
1. 在**原始预训练空间**（未 PCA）算属性名两两余弦；
2. 在 **PCA 投影后**（d_model=600，含复制补维）再算一遍。

关注点：
- 相关对（REB↔OREB、REB↔DREB）应显著高于无关对（REB↔TEAM-NAME、
  FG_PCT↔FT_PCT）；
- 投影后语义不能塌缩（白化会破坏，这里用默认 alpha=0）。

用法::

    python scripts/compare_embedders.py \
        --models /home/pengzegao/models/Qwen3-Embedding-0.6B \
                 sentence-transformers/all-mpnet-base-v2
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from skh.data.collate import build_vocab  # noqa: E402
from skh.data.rotowire import load_split  # noqa: E402
from skh.models.pretrained_vectors import (  # noqa: E402
    CHANNELS,
    attribute_surface,
    collect_channel_tokens,
    encode_texts,
    pca_project,
    resolve_encoder_spec,
)

#: (属性 A, 属性 B, 期望关系)
PAIRS = [
    ("REB", "OREB", "相关"),
    ("REB", "DREB", "相关"),
    ("PTS", "AST", "相关"),
    ("FG_PCT", "FT_PCT", "应低（不同属性）"),
    ("PTS", "MIN", "应低"),
    ("REB", "TEAM-NAME", "应低"),
]


def cosine(M: np.ndarray, i: int, j: int) -> float:
    x, y = M[i], M[j]
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/rebuild_rotowire_fg_ablation_all_present")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--d-model", type=int, default=600)
    ap.add_argument("--dtype", default="float32")
    args = ap.parse_args()

    samples = []
    for split in ("train", "valid", "test"):
        samples += load_split(args.data_root, split)
    vocab = build_vocab(samples)
    ch_tok = collect_channel_tokens(samples)
    attr_tokens = sorted(ch_tok["attr"])
    texts = [attribute_surface(a) for a in attr_tokens]
    ai = {a: i for i, a in enumerate(attr_tokens)}

    for model in args.models:
        spec = resolve_encoder_spec(model)
        pooling = spec["pooling"]
        print("\n" + "=" * 78)
        print(f"模型: {model}")
        print(f"  pooling={pooling}  padding_side={spec['padding_side']}  dtype={args.dtype}")

        H = encode_texts(texts, model_name=model, device=torch.device("cuda"),
                         pooling=pooling, max_length=32, dtype=args.dtype)
        P = pca_project(H, args.d_model, seed=42, whiten_alpha=0.0)

        print(f"\n  {'对':<28} {'期望':<18} {'原始空间':>10} {'PCA后':>10}")
        print("  " + "-" * 70)
        raw_rel, raw_irr, pca_rel, pca_irr = [], [], [], []
        for a, b, expect in PAIRS:
            r = cosine(H, ai[a], ai[b])
            p = cosine(P, ai[a], ai[b])
            print(f"  {a + ' <-> ' + b:<28} {expect:<18} {r:>10.3f} {p:>10.3f}")
            if expect == "相关":
                raw_rel.append(r)
                pca_rel.append(p)
            else:
                raw_irr.append(r)
                pca_irr.append(p)

        print("  " + "-" * 70)
        print(f"  相关对均值: 原始 {np.mean(raw_rel):.3f}  PCA后 {np.mean(pca_rel):.3f}")
        print(f"  无关对均值: 原始 {np.mean(raw_irr):.3f}  PCA后 {np.mean(pca_irr):.3f}")
        gap_r = np.mean(raw_rel) - np.mean(raw_irr)
        gap_p = np.mean(pca_rel) - np.mean(pca_irr)
        print(f"  区分度(差值): 原始 {gap_r:+.3f}  PCA后 {gap_p:+.3f}")
        print(f"  {'PASS' if gap_p > 0.2 else 'WARN'}  "
              f"（判据：PCA 后相关-无关差值 > 0.2）")


if __name__ == "__main__":
    main()
