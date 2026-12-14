"""诊断：解码策略对 CS 指标的影响。

在修复解码逻辑前后对比：
- 旧版：三元组长度绑定实体数 -> 召回率天花板 17%
- 新版：三元组按实体分组整块产出 -> 长度由实体实际拥有的三元组数决定

同时扫描实体停止阈值 ``entity_budget``，观察"选多少实体"的最佳取值。

用法::

    python scripts/diag_decode_budget.py
"""

from __future__ import annotations

import argparse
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


def build_model(ckpt_path: str, vocab_size: int) -> StructuredKnowledgeHunter:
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
    )
    model.load_state_dict(ckpt["model"])
    return model, ckpt, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/ablation_v3_20261125/plus_matching/checkpoints/best.pt")
    ap.add_argument("--data-root", default="data/rebuild_rotowire_fg_ablation_all_present")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--scan-budget", action="store_true", help="扫描实体停止阈值")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    samples = load_split(args.data_root, args.split, limit=None)
    # 词表必须用 train+val+test 全量构建，与训练时一致（vocab=1190）
    all_samples = []
    for sp in ("train", "val", "test"):
        all_samples += load_split(args.data_root, sp, limit=None)
    vocab = build_vocab(all_samples)
    bounds = compute_value_buckets(all_samples, 32)
    ds = CollateDataset(samples, vocab, bounds, 32)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=ds.collate_fn)

    model, ckpt, cfg = build_model(args.ckpt, len(vocab))
    model = model.to(device)
    model.eval()
    print(f"[ckpt] epoch={ckpt.get('epoch')} val_f1={ckpt.get('val_cs_f1')}")

    def run(beam_size: int, max_steps: int | None, budget: float | None):
        preds_t, preds_e, gts_t, gts_e, teids = [], [], [], [], []
        n_ent_pred, n_tri_pred, n_ent_gt, n_tri_gt = 0, 0, 0, 0
        for batch in loader:
            batch = batch.to(device)
            bud = None if budget is None else torch.full(
                (batch.gt_entities.shape[0],), budget, device=device
            )
            with torch.no_grad():
                ent_idx, tri_idx = model.decode(
                    batch, beam_size=beam_size,
                    max_triple_steps=max_steps, entity_budget=bud,
                )
            ent_idx, tri_idx = ent_idx.cpu(), tri_idx.cpu()
            for b in range(ent_idx.shape[0]):
                ne = int((batch.gt_entities[b].cpu() >= 0).sum())
                nt = int((batch.gt_triples[b].cpu() >= 0).sum())
                pe = {int(x) for x in ent_idx[b].tolist() if x >= 0}
                pt = {int(x) for x in tri_idx[b].tolist() if x >= 0}
                ge = {int(x) for x in batch.gt_entities[b].cpu().tolist()[:ne] if x >= 0}
                gt = {int(x) for x in batch.gt_triples[b].cpu().tolist()[:nt] if x >= 0}
                preds_t.append(pt)
                preds_e.append(pe)
                gts_t.append(gt)
                gts_e.append(ge)
                teids.append(batch.triple_entity_ids[b].cpu().tolist())
                n_ent_pred += len(pe)
                n_tri_pred += len(pt)
                n_ent_gt += len(ge)
                n_tri_gt += len(gt)
        res = evaluate_predictions(preds_t, preds_e, gts_t, gts_e, teids)
        return res, n_ent_pred, n_tri_pred, n_ent_gt, n_tri_gt

    print(f"\n{'配置':<32}{'P%':>7}{'R%':>7}{'F1%':>7}"
          f"{'ent_pred':>9}{'tri_pred':>9}{'ent_gt':>8}{'tri_gt':>8}")
    configs = [
        ("beam=5 无预算 (修复后)", 5, None, None),
        ("beam=1 无预算 (修复后)", 1, None, None),
        ("beam=1 max_tri=64", 1, 64, None),
        ("beam=5 max_tri=64", 5, 64, None),
    ]
    if args.scan_budget:
        for b in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
            configs.append((f"beam=1 budget={b}", 1, None, b))
            configs.append((f"beam=5 budget={b}", 5, None, b))

    for label, beam, steps, budget in configs:
        res, nep, ntp, neg, ntg = run(beam, steps, budget)
        print(f"{label:<32}{res.cs_micro.precision*100:>7.2f}{res.cs_micro.recall*100:>7.2f}"
              f"{res.cs_micro.f1*100:>7.2f}{nep:>9}{ntp:>9}{neg:>8}{ntg:>8}")


if __name__ == "__main__":
    main()
