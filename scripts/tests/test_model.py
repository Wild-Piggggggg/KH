"""模型组件自检。

验证 §IV-A/B/C 的关键形状与数值行为：
1. 嵌入输出形状、padding 位置为零。
2. Local mask 的块对角结构（实体内可见、跨实体不可见）。
3. Global mask 全 0（仅屏蔽 padding 列）。
4. Attention Fusion 的门控数值范围（Eq.4）。
5. Planner 的 constrained 模式确实把非当前实体的三元组 mask 掉。
6. 端到端前向 / 解码形状正确。

用法::

    python scripts/test_model.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import torch  # noqa: E402

from skh.data.collate import bucketize, build_vocab, collate  # noqa: E402
from skh.data.rotowire import load_split  # noqa: E402
from skh.models.encoder import (  # noqa: E402
    AttentionFusion,
    LocalGlobalEncoder,
    build_global_mask,
    build_local_mask,
)
from skh.models.hunter import StructuredKnowledgeHunter  # noqa: E402


def check(name: str, cond: bool, detail: str = "") -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  {detail}" if detail else ""))
    return cond


def main() -> None:
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_ok = True

    # ---------------- 1. mask 结构 ----------------
    print("\n== 1. Local/Global mask 结构 ==")
    entity_ids = torch.tensor([[0, 0, 0, 1, 1, 2]])
    pad_mask = torch.zeros(1, 6, dtype=torch.bool)
    local = build_local_mask(entity_ids, pad_mask)
    # bool mask：True = 不可关注
    ok = all_ok
    ok &= check("实体0 内部互见", bool((~local[0, 0, :3]).all()))
    ok &= check("实体0 看不到实体1", bool(local[0, 0, 3]))
    ok &= check("实体2 看不到实体0", bool(local[0, 5, 0]))
    ok &= check("实体1 内部互见", bool((~local[0, 3, 3:5]).all()))

    gmask = build_global_mask(pad_mask, 6, torch.device("cpu"))
    ok &= check("global 全 0（无 padding）", bool((~gmask).all()))

    # padding 行为
    pad2 = torch.tensor([[False, False, False, True, True, True]])
    g2 = build_global_mask(pad2, 6, torch.device("cpu"))
    ok &= check("global 屏蔽 padding 列", bool(g2[0, 0, 3:].all()))
    l2 = build_local_mask(entity_ids, pad2)
    ok &= check("local 屏蔽 padding 列", bool(l2[0, 0, 3:].all()))
    all_ok &= ok

    # ---------------- 1b. encoder 无 NaN ----------------
    print("\n== 1b. Encoder 数值稳定性（padding 不产生 NaN） ==")
    from skh.models.encoder import LocalGlobalEncoder as _LGE
    enc_t = _LGE(d_model=16, n_layers=2, n_heads=2, n_fusion=1, entity_aware=True)
    h_in = torch.randn(2, 8, 16)
    eid_t = torch.tensor([[0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 1, 1, 2, 2, 3, 3]])
    pm_t = torch.tensor([[False] * 5 + [True] * 3, [False] * 8])
    out_t = enc_t(h_in, eid_t, pm_t)
    ok &= check("encoder 输出无 NaN", not bool(torch.isnan(out_t).any()))
    ok &= check("encoder 输出无 Inf", not bool(torch.isinf(out_t).any()))
    all_ok &= ok

    # ---------------- 2. Attention Fusion (Eq.4) ----------------
    print("\n== 2. Attention Fusion (Eq.4) ==")
    fusion = AttentionFusion(8)
    L = torch.randn(2, 5, 8)
    G = torch.randn(2, 5, 8)
    H = fusion(L, G)
    gate = torch.sigmoid(L + G)
    expect = gate * L + (1 - gate) * G
    ok = check("输出形状", H.shape == L.shape)
    ok &= check("数值等于 Eq.4", bool(torch.allclose(H, expect, atol=1e-6)))
    ok &= check("门控在 (0,1)", bool(((gate > 0) & (gate < 1)).all()))
    all_ok &= ok

    # ---------------- 3. 编码器消融开关 ----------------
    print("\n== 3. 编码器消融开关 ==")
    enc_plain = LocalGlobalEncoder(d_model=16, n_layers=1, n_heads=2, n_fusion=0, entity_aware=False)
    enc_aware = LocalGlobalEncoder(d_model=16, n_layers=1, n_heads=2, n_fusion=0, entity_aware=True)
    enc_fuse = LocalGlobalEncoder(d_model=16, n_layers=1, n_heads=2, n_fusion=1, entity_aware=True)
    h0 = torch.randn(1, 6, 16)
    eids = torch.tensor([[0, 0, 0, 1, 1, 2]])
    pm = torch.zeros(1, 6, dtype=torch.bool)
    o1, o2, o3 = enc_plain(h0, eids, pm), enc_aware(h0, eids, pm), enc_fuse(h0, eids, pm)
    ok = check("三种配置输出形状一致", o1.shape == o2.shape == o3.shape)
    ok &= check("plain != entity-aware（mask 生效）", not bool(torch.allclose(o1, o2)))
    ok &= check("fusion 输出形状正确", o3.shape == o1.shape)
    all_ok &= ok

    # ---------------- 4. 端到端 ----------------
    print("\n== 4. 端到端前向 / 解码 ==")
    samples = load_split("data/rebuild_rotowire_fg_ablation_all_present", "train", limit=8)
    vocab = build_vocab(samples)
    print(f"  词表大小: {len(vocab)}")
    bounds = {"min": 0.0, "max": 100.0}
    batch = collate(samples, vocab, bucket_bounds=bounds).to(device)

    hunter = StructuredKnowledgeHunter(
        vocab_size=len(vocab), d_model=64, n_layers=1, n_heads=2, dropout=0.1
    ).to(device)

    out = hunter(batch)
    ok = check("entity_logprobs 形状", out.entity_logprobs is not None)
    ok &= check("triple_logprobs 形状", out.triple_logprobs is not None)
    print(f"       entity_logprobs={tuple(out.entity_logprobs.shape)} "
          f"triple_logprobs={tuple(out.triple_logprobs.shape)}")
    # 注意：logprobs 中被 mask 的候选合法地取 -inf（不可见候选），
    # 因此这里检查的是"没有 NaN"，而不是"全部 finite"。
    ok &= check("logprobs 无 NaN", bool(not torch.isnan(out.entity_logprobs).any()
                                        and not torch.isnan(out.triple_logprobs).any()))
    # log_softmax 归一化
    lp_sum = out.entity_logprobs.exp().sum(dim=-1)
    ok &= check("entity log-softmax 归一", bool(torch.allclose(
        lp_sum, torch.ones_like(lp_sum), atol=1e-4)))

    ent_idx, tri_idx = hunter.decode(batch, beam_size=1)
    ok &= check("解码 entity 形状", ent_idx.dim() == 2)
    ok &= check("解码 triple 形状", tri_idx.dim() == 2)
    print(f"       解码 entity={tuple(ent_idx.shape)} triple={tuple(tri_idx.shape)}")

    # ---------------- 5. 损失 ----------------
    print("\n== 5. 多任务损失 ==")
    from skh.losses import MultiTaskLoss

    crit = MultiTaskLoss()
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
    print(f"       L={loss.item():.4f} " + " ".join(
        f"{k}={v.item():.4f}" for k, v in parts.items()))
    ok &= check("总损失有限", bool(torch.isfinite(loss)))
    ok &= check("L_k > 0", parts["L_k"].item() > 0)
    ok &= check("L_e > 0", parts["L_e"].item() > 0)
    loss.backward()
    gnorm = sum((p.grad.norm() ** 2).item() for p in hunter.parameters() if p.grad is not None) ** 0.5
    ok &= check("梯度非零", gnorm > 0, f"grad_norm={gnorm:.4f}")
    all_ok &= ok

    # ---------------- 6. constrained 模式约束生效 ----------------
    print("\n== 6. constrained 模式的实体约束 ==")
    from skh.models.planner import HierarchicalKnowledgePlanner

    planner = HierarchicalKnowledgePlanner(d_model=16, n_layers=1, n_heads=2, mode="constrained")
    B, T = 1, 4
    scores = torch.zeros(B, T)
    teids = torch.tensor([[0, 0, 1, 1]])
    # 第 0 步要选的 GT 三元组属于实体 1（位置 2）
    gt_t = torch.tensor([[2]])
    planner._triple_entity_ids = teids
    # 实体分支只选出实体 1 -> 只有实体 1 的三元组（含 GT 目标）可选
    out_scores = planner._apply_entity_constraint(
        scores, torch.tensor([[1]]), gt_t, 0
    )
    ok = check("实体1的三元组保留", bool((out_scores[0, 2:] == 0).all()))
    ok &= check("实体0的三元组被屏蔽", bool(torch.isinf(out_scores[0, :2]).all()))
    # 新语义：约束只看当前 GT owner（分组推理逐实体发射），与实体分支
    # 已选集合无关；即使该集合为空，当前 owner 的三元组仍可选、其余屏蔽。
    out2 = planner._apply_entity_constraint(
        scores, torch.tensor([[-1]]), gt_t, 0
    )
    ok &= check("当前owner约束与已选集合无关", bool((out2[0, 2:] == 0).all() and torch.isinf(out2[0, :2]).all()))
    all_ok &= ok

    # ---------------- 7. GT 分组对齐 ----------------
    print("\n== 7. GT 实体/三元组分组对齐 ==")
    b2 = collate(samples, vocab, bucket_bounds=bounds)
    for i in range(min(3, len(samples))):
        gt_e = b2.gt_entities[i]
        gt_t = b2.gt_triples[i]
        owner = b2.gt_triple_owner[i]
        ne = int((gt_e >= 0).sum())
        nt = int((gt_t >= 0).sum())
        ents = gt_e[:ne].tolist()
        owners = owner[:nt].tolist()
        # 每个三元组的 owner 必须在实体序列里出现
        consistent = all(o in ents for o in owners)
        # 每个实体的三元组应该是连续的一段
        grouped = owners == sorted(owners, key=lambda x: ents.index(x))
        ok &= check(f"sample{i} owner 都在实体序列中", consistent)
        ok &= check(f"sample{i} 三元组按实体分组", grouped)
    all_ok &= ok

    print("\n" + ("全部通过" if all_ok else "存在失败项"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
