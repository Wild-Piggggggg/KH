"""最终评测：在验证集上细搜解码超参，然后在测试集上报告最终指标。

严格遵守"测试集只用一次"的原则：
1. 在 **val** 上做细粒度网格搜索，选出最优解码配置；
2. 把该配置**原封不动**地应用到 **test** 上，只跑一次，输出最终指标；
3. 同时报告"旧版解码逻辑"的基线（可选 --with-baseline）做对照。

用法::

    python scripts/eval_final.py --ckpt results/paperfix_20261215/rotowire_paperfix__s42/checkpoints/best.pt
    python scripts/eval_final.py --with-baseline
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import torch
from torch.utils.data import DataLoader

from skh.data.collate import build_vocab, compute_value_buckets
from skh.data.rotowire import load_split
from skh.metrics.content_selection import evaluate_predictions
from skh.models.hunter import StructuredKnowledgeHunter
from train import CollateDataset

# 论文目标值（Table VI 最优配置）
PAPER_TABLE_VI = {
    "only_triple":   {"p": 46.88, "r": 65.07, "f1": 54.49},
    "plus_entity":   {"p": 49.22, "r": 68.24, "f1": 57.03},
    "plus_matching": {"p": 50.16, "r": 71.61, "f1": 57.25},
}


def build_model(ckpt_path: str, vocab_size: int, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = StructuredKnowledgeHunter(
        vocab_size=vocab_size,
        d_model=cfg.get("d_model", 600),
        n_layers=cfg.get("n_layers", 2),
        n_heads=cfg.get("n_heads", 2),
        dropout=cfg.get("dropout", 0.2),
        n_fusion=cfg.get("n_fusion", 1),
        entity_aware=cfg.get("entity_aware", True),
        fusion_mode=cfg.get("fusion_mode", "parallel"),
        planner_mode=cfg.get("planner_mode", "constrained"),
        n_value_buckets=cfg.get("n_value_buckets", 32),
        max_steps=cfg.get("max_steps", 128),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt, cfg


def evaluate(model, loader, device, beam_size, max_entities, triples_per_entity):
    preds_t, preds_e, gts_t, gts_e, teids = [], [], [], [], []
    for batch in loader:
        batch = batch.to(device)
        with torch.no_grad():
            ent_idx, tri_idx = model.decode(
                batch, beam_size=beam_size,
                max_entities=max_entities,
                triples_per_entity=triples_per_entity,
            )
        ent_idx, tri_idx = ent_idx.cpu(), tri_idx.cpu()
        for b in range(ent_idx.shape[0]):
            ne = int((batch.gt_entities[b].cpu() >= 0).sum())
            nt = int((batch.gt_triples[b].cpu() >= 0).sum())
            preds_t.append({int(x) for x in tri_idx[b].tolist() if x >= 0})
            preds_e.append({int(x) for x in ent_idx[b].tolist() if x >= 0})
            gts_t.append({int(x) for x in batch.gt_triples[b].cpu().tolist()[:nt] if x >= 0})
            gts_e.append({int(x) for x in batch.gt_entities[b].cpu().tolist()[:ne] if x >= 0})
            teids.append(batch.triple_entity_ids[b].cpu().tolist())
    return evaluate_predictions(preds_t, preds_e, gts_t, gts_e, teids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/paperfix_20261215/rotowire_paperfix__s42/checkpoints/best.pt")
    ap.add_argument("--data-root", default="data/rebuild_rotowire_fg_ablation_all_present")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", default="results/paperfix_20261215/rotowire_paperfix__s42/tables/final_eval.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_samples = []
    for sp in ("train", "val", "test"):
        all_samples += load_split(args.data_root, sp, limit=None)
    vocab = build_vocab(all_samples)
    bounds = compute_value_buckets(all_samples, 32)

    # Prefer the exact vocab saved in the checkpoint (train-split vocab
    # since the transductive-vocab fix); fall back to rebuilding.
    try:
        _ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        if _ck.get("vocab_itos"):
            from skh.models.embeddings import Vocabulary as _Vocab
            _v = _Vocab(); _v.itos = list(_ck["vocab_itos"]); _v.stoi = {t:i for i,t in enumerate(_v.itos)}
            vocab = _v
            print(f"[vocab] from ckpt vocab_itos size={len(_v.itos)}")
            if _ck.get("bucket_bounds"): bounds = _ck["bucket_bounds"]
    except Exception as _e:
        print(f"[vocab] ckpt vocab unavailable ({_e}); using rebuilt vocab")

    loaders = {}
    for sp in ("val", "test"):
        samples = load_split(args.data_root, sp, limit=None)
        ds = CollateDataset(samples, vocab, bounds, 32)
        loaders[sp] = (DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                  collate_fn=ds.collate_fn), len(samples))

    model, ckpt, cfg = build_model(args.ckpt, len(vocab), device)
    print(f"[ckpt] epoch={ckpt.get('epoch')} val_f1={ckpt.get('val_cs_f1')}")
    print(f"[data] val={loaders['val'][1]} test={loaders['test'][1]}")

    # ---- 1. 验证集细搜 ----
    beam_grid = [1, 5]
    ent_grid = [8, 9, 10, 11, 12, 13, 14]
    tpe_grid = [2, 3, 4, 5, 6]

    print("\n[1/2] 验证集细网格搜索 ...")
    best = None
    for beam, ment, tpe in itertools.product(beam_grid, ent_grid, tpe_grid):
        res = evaluate(model, loaders["val"][0], device, beam, ment, tpe)
        f1 = res.cs_micro.f1
        if best is None or f1 > best[0]:
            best = (f1, beam, ment, tpe, res)
    f1, beam, ment, tpe, val_res = best
    print(f"  最优: beam={beam} max_entities={ment} triples_per_entity={tpe}")
    print(f"  val: P={val_res.cs_micro.precision*100:.2f} R={val_res.cs_micro.recall*100:.2f} "
          f"F1={f1*100:.2f} | entF1={val_res.entity_micro.f1*100:.2f}")

    # ---- 2. 测试集最终评测 ----
    print("\n[2/2] 测试集最终评测（配置固定，不再调参）...")
    test_res = evaluate(model, loaders["test"][0], device, beam, ment, tpe)
    print(f"  TEST: CS P={test_res.cs_micro.precision*100:.2f} "
          f"R={test_res.cs_micro.recall*100:.2f} F1={test_res.cs_micro.f1*100:.2f}")
    print(f"        CS-macro F1={test_res.cs_macro.f1*100:.2f} | "
          f"Entity F1={test_res.entity_micro.f1*100:.2f} | "
          f"hier F1={test_res.hierarchy.f1*100:.2f}")

    out = {
        "decode_config": {
            "beam_size": beam,
            "max_entities": ment,
            "triples_per_entity": tpe,
        },
        "val": val_res.as_dict(),
        "test": test_res.as_dict(),
        "paper_reference_table_vi_best": PAPER_TABLE_VI["plus_matching"],
    }
    out_path = args.out if os.path.isabs(args.out) else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.out
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\n[out] -> {out_path}")


if __name__ == "__main__":
    main()
