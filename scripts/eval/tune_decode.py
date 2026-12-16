"""解码超参网格搜索（用验证集选超参，测试集只做最终报告）。

修复解码逻辑后，可调的超参有三类：
1. ``beam_size``：beam 搜索宽度（论文用 5）
2. ``max_entities``：最多选多少个实体（GT 平均 9.9）
3. ``triples_per_entity``：每个实体最多取多少个三元组（GT 平均 5.2）

因为这些是解码期超参（不涉及训练），在验证集上网格搜索是标准做法，
可以避免用测试集调参。

用法::

    python scripts/tune_decode.py --split val
    python scripts/tune_decode.py --split val --full
"""

from __future__ import annotations

import argparse
import itertools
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/paperfix_20261215/rotowire_paperfix__s42/checkpoints/best.pt")
    ap.add_argument("--data-root", default="data/rebuild_rotowire_fg_ablation_all_present")
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--full", action="store_true", help="更细的网格")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_samples = []
    for sp in ("train", "val", "test"):
        all_samples += load_split(args.data_root, sp, limit=None)
    vocab = build_vocab(all_samples)
    bounds = compute_value_buckets(all_samples, 32)

    samples = load_split(args.data_root, args.split, limit=None)
    ds = CollateDataset(samples, vocab, bounds, 32)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=ds.collate_fn)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)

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
    cfg = ckpt["config"]
    model = StructuredKnowledgeHunter(
        vocab_size=len(vocab),
        d_model=cfg.get("d_model", 600),
        n_layers=cfg.get("n_layers", 2),
        n_heads=cfg.get("n_heads", 2),
        dropout=cfg.get("dropout", 0.2),
        n_fusion=cfg.get("n_fusion", 1),
        entity_aware=cfg.get("entity_aware", True),
        fusion_mode=cfg.get("fusion_mode", "parallel"),
        planner_mode=cfg.get("planner_mode", "constrained"),
        n_value_buckets=cfg.get("n_value_buckets", 32),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[ckpt] epoch={ckpt.get('epoch')} val_f1={ckpt.get('val_cs_f1')}")
    print(f"[data] split={args.split} n={len(samples)}")

    def run(beam_size, max_entities, triples_per_entity):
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
        res = evaluate_predictions(preds_t, preds_e, gts_t, gts_e, teids)
        return res

    if args.full:
        beam_grid = [1, 5]
        ent_grid = [8, 10, 12, 14, 16, 20, None]
        tpe_grid = [3, 4, 5, 6, 8, 10, None]
    else:
        beam_grid = [1, 5]
        ent_grid = [10, 12, 16, None]
        tpe_grid = [4, 6, 8, None]

    results = []
    for beam, ment, tpe in itertools.product(beam_grid, ent_grid, tpe_grid):
        res = run(beam, ment, tpe)
        results.append((res.cs_micro.f1, res.cs_micro.precision, res.cs_micro.recall,
                        beam, ment, tpe, res.entity_micro.f1))
        print(f"beam={beam} max_ent={str(ment):>4} tpe={str(tpe):>4} | "
              f"P={res.cs_micro.precision*100:6.2f} R={res.cs_micro.recall*100:6.2f} "
              f"F1={res.cs_micro.f1*100:6.2f} | entF1={res.entity_micro.f1*100:6.2f}")

    results.sort(key=lambda x: -x[0])
    print("\n=== Top 10 (按 CS F1) ===")
    print(f"{'beam':>5}{'max_ent':>9}{'tpe':>6}{'P%':>8}{'R%':>8}{'F1%':>8}{'entF1%':>9}")
    for f1, p, r, beam, ment, tpe, ef1 in results[:10]:
        print(f"{beam:>5}{str(ment):>9}{str(tpe):>6}{p*100:>8.2f}{r*100:>8.2f}{f1*100:>8.2f}{ef1*100:>9.2f}")


if __name__ == "__main__":
    main()
