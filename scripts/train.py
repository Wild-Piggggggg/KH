"""Structured Knowledge Hunter 训练脚本。

论文 §V-C 的实现细节（全部照搬）：
    - word embedding size = 600（§V-C："we adopt the settings from [13] with a
      word embedding size of 600"）
    - encoder / decoder 都是 2 层 2 头（§V-C："composed of two transformer
      encoder or decoder layers with two multi-attention heads"）
    - AdamW, learning rate = 1e-4（§V-C："we employ the AdamW optimizer with a
      learning rate of 1e-4"）
    - dropout = 0.2（§V-C）
    - beam size = 5（推理期，§V-C）
    - 训练 30 epoch，用**验证集 content selection F1** 选最优 checkpoint
      （§V-C："The knowledge planner is trained for 30 epochs, and the best
      checkpoint is selected based on the content selection F1 score"）

用法::

    python scripts/train.py --config configs/rotowire_local.yaml
    python scripts/train.py --data-root data/local --epochs 30 --d-model 600
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from skh.data.collate import build_vocab, collate, compute_value_buckets  # noqa: E402
from skh.data.rotowire import load_split  # noqa: E402
from skh.losses import MultiTaskLoss  # noqa: E402
from skh.metrics.content_selection import evaluate_predictions  # noqa: E402
from skh.models.hunter import StructuredKnowledgeHunter  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class Config:
    # ---- 数据 ----
    data_root: str = "data/local"
    train_split: str = "train"
    val_split: str = "val"
    test_split: str = "test"

    # ---- 模型 ----
    d_model: int = 600          # 论文 §V-C: word embedding size = 600
    n_layers: int = 2           # 论文 §V-C: 2 层
    n_heads: int = 2            # 论文 §V-C: 2 头
    dropout: float = 0.2        # 论文 §V-C
    n_fusion: int = 1           # LG 融合层数 N（Table V）
    entity_aware: bool = True   # False = Plain Transformer Encoder
    fusion_mode: str = "parallel"
    planner_mode: str = "constrained"   # constrained / unconstrained
    max_steps: int = 128

    # ---- 训练 ----
    epochs: int = 30            # 论文 §V-C
    batch_size: int = 8
    lr: float = 1e-4            # 论文 §V-C
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    beam_size: int = 5          # 论文 §V-C
    warmup_steps: int = 200
    seed: int = 42

    # ---- 损失权重（消融 Table VI 用）----
    w_triple: float = 1.0
    w_entity: float = 1.0
    w_matching: float = 1.0

    # ---- 输出 ----
    output_dir: str = "results/run_local"
    n_value_buckets: int = 32
    eval_every: int = 1         # 每几个 epoch 用贪心解码评测一次

    # ---- 解码期超参（在验证集上网格搜索得到，不参与训练）----
    max_entities: Optional[int] = None      # 最多选多少个实体
    triples_per_entity: Optional[int] = None  # 每个实体最多取多少个三元组


def load_config(args) -> Config:
    cfg = Config()
    if getattr(args, "config", None):
        import yaml
        with open(args.config, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    # 命令行覆盖
    for k, v in vars(args).items():
        if k in ("config", "func") or v is None:
            continue
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


class CollateDataset(torch.utils.data.Dataset):
    """把 Sample 列表包装成 Dataset + collate_fn。"""

    def __init__(self, samples: List, vocab, bucket_bounds: Dict[str, float],
                 n_buckets: int = 32):
        self.samples = samples
        self.vocab = vocab
        self.bucket_bounds = bucket_bounds
        self.n_buckets = n_buckets

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]

    def collate_fn(self, batch):
        return collate(
            batch, self.vocab,
            bucket_bounds=self.bucket_bounds,
            n_buckets=self.n_buckets,
        )


@torch.no_grad()
def run_eval(
    model: StructuredKnowledgeHunter,
    loader: DataLoader,
    device: torch.device,
    beam_size: int = 1,
    max_batches: Optional[int] = None,
    max_entities: Optional[int] = None,
    triples_per_entity: Optional[int] = None,
) -> dict:
    """推理评测：解码 -> 计算 CS / Entity 指标。

    Args:
        max_entities: 最多选多少个实体（解码期超参）。
        triples_per_entity: 每个实体最多取多少个三元组（组内 top-k）。
    """
    model.eval()
    pred_triples: List[set] = []
    pred_entities: List[set] = []
    gt_triples: List[set] = []
    gt_entities: List[set] = []
    triple_entity_ids: List[List[int]] = []

    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        batch = batch.to(device)
        ent_idx, tri_idx = model.decode(
            batch, beam_size=beam_size,
            max_entities=max_entities,
            triples_per_entity=triples_per_entity,
        )

        ent_idx_c = ent_idx.cpu()
        tri_idx_c = tri_idx.cpu()

        for b in range(ent_idx_c.shape[0]):
            ne = int((batch.gt_entities[b].cpu() >= 0).sum())
            nt = int((batch.gt_triples[b].cpu() >= 0).sum())

            pe = {int(x) for x in ent_idx_c[b].tolist() if x >= 0}
            pt = {int(x) for x in tri_idx_c[b].tolist() if x >= 0}

            ge = {int(x) for x in batch.gt_entities[b].cpu().tolist()[:ne] if x >= 0}
            gt = {int(x) for x in batch.gt_triples[b].cpu().tolist()[:nt] if x >= 0}

            pred_entities.append(pe)
            pred_triples.append(pt)
            gt_entities.append(ge)
            gt_triples.append(gt)
            triple_entity_ids.append(batch.triple_entity_ids[b].cpu().tolist())

    res = evaluate_predictions(
        pred_triples, pred_entities, gt_triples, gt_entities, triple_entity_ids
    )
    model.train()
    return res.as_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML 配置文件")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-fusion", type=int, default=None)
    ap.add_argument("--planner-mode", default=None, choices=["constrained", "unconstrained"])
    ap.add_argument("--entity-aware", dest="entity_aware", action="store_true", default=None)
    ap.add_argument("--no-entity-aware", dest="entity_aware", action="store_false")
    ap.add_argument("--w-triple", type=float, default=None)
    ap.add_argument("--w-entity", type=float, default=None)
    ap.add_argument("--w-matching", type=float, default=None)
    ap.add_argument("--beam-size", type=int, default=None)
    ap.add_argument("--max-train-batches", type=int, default=None, help="调试：限制每 epoch 批数")
    ap.add_argument("--eval-every", type=int, default=1, help="每几个 epoch 评一次")
    ap.add_argument("--quick", action="store_true", help="快速冒烟：2 epoch + 少量 batch")
    args = ap.parse_args()

    cfg = load_config(args)
    if args.quick:
        cfg.epochs = 2
        cfg.batch_size = 4
    os.makedirs(cfg.output_dir, exist_ok=True)
    os.makedirs(os.path.join(cfg.output_dir, "logs"), exist_ok=True)
    os.makedirs(os.path.join(cfg.output_dir, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(cfg.output_dir, "tables"), exist_ok=True)

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------------- 数据 ----------------
    print(f"[data] 加载 {cfg.data_root} ...")
    train_samples = load_split(cfg.data_root, cfg.train_split)
    val_samples = load_split(cfg.data_root, cfg.val_split)
    test_samples = load_split(cfg.data_root, cfg.test_split)
    print(f"[data] train={len(train_samples)} val={len(val_samples)} test={len(test_samples)}")

    vocab = build_vocab(train_samples + val_samples + test_samples)
    bucket_bounds = compute_value_buckets(train_samples + val_samples + test_samples,
                                          cfg.n_value_buckets)
    print(f"[data] vocab={len(vocab)} value_range=[{bucket_bounds['min']:.1f}, {bucket_bounds['max']:.1f}]")

    train_ds = CollateDataset(train_samples, vocab, bucket_bounds, cfg.n_value_buckets)
    val_ds = CollateDataset(val_samples, vocab, bucket_bounds, cfg.n_value_buckets)
    test_ds = CollateDataset(test_samples, vocab, bucket_bounds, cfg.n_value_buckets)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        collate_fn=train_ds.collate_fn, num_workers=2, drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        collate_fn=val_ds.collate_fn, num_workers=2,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        collate_fn=test_ds.collate_fn, num_workers=2,
    )

    # ---------------- 模型 ----------------
    model = StructuredKnowledgeHunter(
        vocab_size=len(vocab),
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        dropout=cfg.dropout,
        n_fusion=cfg.n_fusion,
        entity_aware=cfg.entity_aware,
        fusion_mode=cfg.fusion_mode,
        planner_mode=cfg.planner_mode,
        n_value_buckets=cfg.n_value_buckets,
        max_steps=cfg.max_steps,
    ).to(device)
    print(f"[model] 参数 {model.num_parameters() / 1e6:.2f}M  device={device}")

    crit = MultiTaskLoss(
        w_triple=cfg.w_triple, w_entity=cfg.w_entity, w_matching=cfg.w_matching
    )
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    total_steps = max(1, len(train_loader) * cfg.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=total_steps,
        pct_start=min(0.1, cfg.warmup_steps / max(1, total_steps)),
        anneal_strategy="cos",
    )

    # ---------------- 配置落盘 ----------------
    cfg_path = os.path.join(cfg.output_dir, "config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, ensure_ascii=False)
    print(f"[run] 配置 -> {cfg_path}")

    log_path = os.path.join(cfg.output_dir, "logs", "train.log")
    log_file = open(log_path, "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"[run] 输出目录: {cfg.output_dir}")
    log(f"[run] 参数: {json.dumps(asdict(cfg), ensure_ascii=False)}")

    best_f1 = -1.0
    best_epoch = -1
    history: List[dict] = []
    global_step = 0
    t_start = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        parts_acc = {"L_k": 0.0, "L_e": 0.0, "L_m": 0.0}

        for bi, batch in enumerate(train_loader):
            if args.max_train_batches is not None and bi >= args.max_train_batches:
                break
            batch = batch.to(device)
            out = model(batch)
            loss, parts = crit(
                entity_logprobs=out.entity_logprobs,
                triple_logprobs=out.triple_logprobs,
                entity_indices=out.entity_indices,
                triple_indices=out.triple_indices,
                gt_entities=batch.gt_entities,
                gt_triples=batch.gt_triples,
                triple_entity_ids=batch.triple_entity_ids,
                num_entities=batch.num_entities,
                gt_triple_owner=batch.gt_triple_owner,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            global_step += 1

            epoch_loss += loss.item()
            n_batches += 1
            for k in parts_acc:
                parts_acc[k] += float(parts[k].item())

        msg = (
            f"[epoch {epoch:3d}] loss={epoch_loss / max(1, n_batches):.4f} "
            + " ".join(f"{k}={v / max(1, n_batches):.4f}" for k, v in parts_acc.items())
            + f" lr={sched.get_last_lr()[0]:.2e} elapsed={time.time() - t_start:.0f}s"
        )

        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            # 用贪心解码评测（beam 在最终评估时用）
            metrics = run_eval(
                model, val_loader, device, beam_size=1,
                max_entities=cfg.max_entities,
                triples_per_entity=cfg.triples_per_entity,
            )
            f1 = metrics["cs_micro_f1"]
            msg += (
                f" | val CS P={metrics['cs_micro_precision'] * 100:.2f} "
                f"R={metrics['cs_micro_recall'] * 100:.2f} F1={f1 * 100:.2f}"
                f" | ent F1={metrics['entity_micro_f1'] * 100:.2f}"
            )
            history.append({"epoch": epoch, "train_loss": epoch_loss / max(1, n_batches),
                            **{k: v for k, v in metrics.items()}})

            if f1 > best_f1:
                best_f1 = f1
                best_epoch = epoch
                ckpt = os.path.join(cfg.output_dir, "checkpoints", "best.pt")
                torch.save({
                    "model": model.state_dict(),
                    "config": asdict(cfg),
                    "vocab_itos": vocab.itos,
                    "bucket_bounds": bucket_bounds,
                    "epoch": epoch,
                    "val_cs_f1": f1,
                }, ckpt)
                msg += f"  * saved (best F1={f1 * 100:.2f})"

        log(msg)

    # ---------------- 最终测试（用 beam）----------------
    log(f"\n[final] 加载最佳 checkpoint (epoch {best_epoch}, val F1={best_f1 * 100:.2f})")
    ckpt_path = os.path.join(cfg.output_dir, "checkpoints", "best.pt")
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])

    test_metrics = run_eval(
        model, test_loader, device, beam_size=cfg.beam_size,
        max_entities=cfg.max_entities,
        triples_per_entity=cfg.triples_per_entity,
    )
    log(f"[final] TEST (beam={cfg.beam_size}): "
        f"CS P={test_metrics['cs_micro_precision'] * 100:.2f} "
        f"R={test_metrics['cs_micro_recall'] * 100:.2f} "
        f"F1={test_metrics['cs_micro_f1'] * 100:.2f} "
        f"| CS-macro F1={test_metrics['cs_macro_f1'] * 100:.2f} "
        f"| Entity F1={test_metrics['entity_micro_f1'] * 100:.2f} "
        f"| hier F1={test_metrics['hier_f1'] * 100:.2f}")

    summary = {
        "config": asdict(cfg),
        "best_epoch": best_epoch,
        "best_val_cs_f1": best_f1,
        "test_metrics": test_metrics,
        "history": history,
    }
    with open(os.path.join(cfg.output_dir, "tables", "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    log(f"[final] 结果 -> {os.path.join(cfg.output_dir, 'tables', 'summary.json')}")
    log_file.close()


if __name__ == "__main__":
    main()
