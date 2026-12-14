"""离线预计算预训练语义向量，缓存成 npz。

用法::

    # 预计算（默认模型 all-mpnet-base-v2，768 维，mean pooling）
    python scripts/precompute_pretrained_vectors.py

    # Qwen3-Embedding-0.6B（1024 维，last_token pooling，本地模型目录）
    python scripts/precompute_pretrained_vectors.py \
        --model /home/pengzegao/models/Qwen3-Embedding-0.6B \
        --dtype bfloat16

    # 指定模型与缓存路径
    python scripts/precompute_pretrained_vectors.py \
        --model BAAI/bge-base-en-v1.5 \
        --cache data/rebuild_rotowire_fg_ablation_all_present/pretrained/bge_base_d600.npz

脚本会：
1. 加载 train/val/test 全部样本（词表是 transductive 构建的，见 train.py）。
2. 统计四个通道各自实际用到的 token。
3. 把每个 token 转成自然语言表面形式，用预训练模型编码。
4. **分通道** PCA 投影到 d_model 维，整体缩放到标准差 1.0（不做逐维白化——
   白化会破坏语义关系，见 PRETRAINED_EMB.md）。
5. 写入 npz 缓存（含词表哈希、模型名、d_model、池化方式、白化参数、
   指令，用于有效性校验）。

**训练脚本会自动调用本脚本的逻辑**：若缓存缺失或与当前词表/参数不匹配，
``train.py`` 会在启动时自动重建缓存（可用 ``--pretrained-rebuild`` 强制重建）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from skh.data.collate import build_vocab  # noqa: E402
from skh.data.rotowire import load_split  # noqa: E402
from skh.models.pretrained_vectors import (  # noqa: E402
    CHANNELS,
    collect_channel_tokens,
    load_or_build_init,
    resolve_encoder_spec,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default="data/rebuild_rotowire_fg_ablation_all_present")
    ap.add_argument("--train-split", default="train")
    ap.add_argument("--val-split", default="valid")
    ap.add_argument("--test-split", default="test")
    ap.add_argument("--model", default="sentence-transformers/all-mpnet-base-v2",
                    help="预训练模型名或本地路径")
    ap.add_argument("--d-model", type=int, default=600, help="投影目标维度")
    ap.add_argument("--cache", default=None,
                    help="缓存路径（默认 data/<root>/pretrained/<tag>.npz）")
    ap.add_argument("--pooling", default=None, choices=["mean", "cls", "last_token"],
                    help="池化方式（默认按模型自动选：mpnet->mean, Qwen3->last_token）")
    ap.add_argument("--instruct", default=None,
                    help="任务指令（非空时会给每条文本加 Instruct 前缀）")
    ap.add_argument("--max-length", type=int, default=32, help="编码截断长度")
    ap.add_argument("--dtype", default="float32",
                    choices=["float32", "float16", "bfloat16"], help="模型加载精度")
    ap.add_argument("--n-remove-common", type=int, default=0,
                    help="PCA 前去掉的公共主方向个数（0=不去；各向异性编码器可试 1）")
    ap.add_argument("--whiten-alpha", type=float, default=0.0,
                    help="白化强度：0=不白化(保留PCA方差结构与语义关系)，1=完全白化(会破坏语义)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rebuild", action="store_true", help="强制重建缓存")
    args = ap.parse_args()

    tag = args.model.rstrip("/").split("/")[-1]
    cache = args.cache or os.path.join(
        args.data_root, "pretrained", f"{tag}_d{args.d_model}.npz"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    t0 = time.time()
    print(f"[data] 加载 {args.data_root} ...")
    samples = []
    for split in (args.train_split, args.val_split, args.test_split):
        samples += load_split(args.data_root, split)
    print(f"[data] 样本 {len(samples)}  ({time.time() - t0:.1f}s)")

    vocab = build_vocab(samples)
    print(f"[data] 词表 {len(vocab)}")

    channel_tokens = collect_channel_tokens(samples)
    for ch in CHANNELS:
        print(f"[data] 通道 {ch:7s} 唯一 token {len(channel_tokens[ch])}")

    spec = resolve_encoder_spec(args.model)
    eff_pooling = args.pooling or spec["pooling"]
    print(f"[model] {args.model}  pooling={eff_pooling}  "
          f"padding_side={spec['padding_side']}  dtype={args.dtype}")

    t0 = time.time()
    init = load_or_build_init(
        vocab.itos, channel_tokens,
        model_name=args.model,
        d_model=args.d_model,
        cache_path=cache,
        device=device,
        seed=args.seed,
        pooling=eff_pooling,
        rebuild=args.rebuild,
        whiten_alpha=args.whiten_alpha,
        instruct=args.instruct,
        max_length=args.max_length,
        dtype=args.dtype,
        n_remove_common=args.n_remove_common,
    )
    elapsed = time.time() - t0

    print(f"\n[done] 耗时 {elapsed:.1f}s")
    print(f"[done] 模型 {args.model}  pooling={init.meta.get('pooling')}  "
          f"hidden={init.meta.get('hidden_size')}  "
          f"d_model={args.d_model}  whiten_alpha={init.meta.get('whiten_alpha')}")
    for ch in CHANNELS:
        print(f"[done] 通道 {ch:7s} 覆盖率 {init.coverage.get(ch, 0.0):.1%}")
    print(f"[done] 缓存 -> {cache}")

    meta_path = os.path.splitext(cache)[0] + "_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(init.meta, f, ensure_ascii=False, indent=2)
    print(f"[done] 元信息 -> {meta_path}")


if __name__ == "__main__":
    main()
