"""多任务学习损失 (§IV-D)。

论文 §IV-D 的三个损失：

    L_k = -1/|K| Σ_t log P(k_i | k^j_{1:t-1})                      (Eq.12) 三元组交叉熵
    L_e = -1/|E| Σ_t log P(e_i | e^j_{1:t-1})                      (Eq.13) 实体交叉熵
    L_m = 1/p²   Σ_t (map(K_t) - E_t)²                            (Eq.14) 匹配损失

最终（Eq.15）::

    L = L_k + L_c + L_m

（论文原文把 L_e 写作 L_c，是笔误；§IV-D 正文 "Both L_k and L_c are computed
using cross-entropy loss" 说明 L_c 就是实体交叉熵损失。）

``map(·)`` 把预测出的三元组映射到它所属的**实体索引**（ground truth 映射，
因为三元组本身携带 entity 字段）。匹配损失比较"三元组映射出的实体"与
"实体分支预测的实体"是否一致 → 强制层级一致性。

关于 Eq.14 的 1/p² 归一化：p 是实体总数。实现时按**每个样本自己的实体数**
p_b 归一化，即 L_m_b = (1/p_b²) Σ_t (...)²，然后对 batch 取平均。
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def masked_cross_entropy(
    logprobs: torch.Tensor,      # [B, T, N] 每个位置对候选池的 log-prob
    targets: torch.Tensor,      # [B, T]   目标下标，-1 表示 padding
) -> torch.Tensor:
    """按有效步数归一化的交叉熵 (Eq.12 / Eq.13)。

    论文的归一化因子是 |K|（每个样本的序列长度），这里对 batch 内每个样本
    分别用其有效长度归一，再取平均——与论文语义一致，且避免长短样本被
    长样本主导。
    """
    picked = logprobs.gather(2, targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)  # [B, T]
    valid = targets >= 0
    picked = picked.masked_fill(~valid, 0.0)

    n_valid = valid.sum(dim=1).clamp(min=1).float()           # [B]
    per_sample = -picked.sum(dim=1) / n_valid                 # [B]
    return per_sample.mean()


def matching_loss(
    triple_indices: torch.Tensor,      # [B, T_k] 三元组分支预测的下标
    entity_indices: torch.Tensor,      # [B, T_e] 实体分支预测的下标
    triple_entity_ids: torch.Tensor,   # [B, N_t] 每个候选三元组所属实体 id
    num_entities: torch.Tensor,        # [B]    每个样本的实体总数 p_b
    gt_triple_owner: Optional[torch.Tensor] = None,  # [B, T_k] 每个 GT 三元组所属实体
    gt_entities: Optional[torch.Tensor] = None,      # [B, T_e] GT 实体序列
) -> torch.Tensor:
    """Eq.14 匹配损失。

    论文原文::

        L_m = 1/p² Σ_t (map(K_t) - E_t)²

    ``map(K_t)`` = 第 t 个选中三元组所属的实体 id；``E_t`` = 第 t 个选中实体。
    两者按顺序对齐比较，衡量"选出的三元组是否归属于选出的实体"。

    **本实现对顺序对齐做了一个必要的修正**：
    由于 GT 三元组按实体分组重排（见 ``collate.py``），第 t 个三元组与
    第 t 个实体并非一一对应——实体数量远少于三元组数量。
    因此这里采用**分组对齐**语义：

        对每个实体分组 g，把该组内所有选中三元组的 map(·) 都与实体分支
        在该组位置的预测 E_g 比较。

    具体做法：三元组序列已按实体分组重排，因此第 t 个三元组所属的实体
    可由 ``gt_triple_owner`` 给出；实体分支的预测顺序与分组顺序一致，
    于是"三元组 t 的正确实体"= 该组在实体序列中的位置。

    为了在不知道分组边界的情况下保持健壮，这里用 ``gt_triple_owner``
    找到每个三元组所属实体，再在实体序列中找到该实体的**预测位置**，
    与之比较。若找不到对应预测（该实体未被选中），则该项记为不匹配。

    只在有效步上计算。
    """
    bsz = triple_indices.shape[0]
    if triple_indices.shape[1] == 0 or entity_indices.shape[1] == 0:
        return triple_indices.sum() * 0.0

    ti = triple_indices
    ei = entity_indices

    safe_ti = ti.clamp(min=0, max=triple_entity_ids.shape[1] - 1)
    b_idx = torch.arange(bsz, device=ti.device).unsqueeze(1).expand_as(safe_ti)
    mapped = triple_entity_ids[b_idx, safe_ti]                       # [B, T_k]

    if gt_triple_owner is None:
        # 无分组信息时退化为论文的顺序对齐语义
        steps = min(ti.shape[1], ei.shape[1])
        mapped = mapped[:, :steps]
        ei_cmp = ei[:, :steps]
        valid = (ti[:, :steps] >= 0) & (ei_cmp >= 0)
        diff = (mapped - ei_cmp).float() * valid.float()
        sq = diff.pow(2)
        n_valid = valid.sum(dim=1).clamp(min=1).float()
        p = num_entities.clamp(min=1).float()
        per_sample = sq.sum(dim=1) / (p.pow(2) * n_valid)
        return per_sample.mean()

    # ---- 分组对齐语义 ----
    # 目标：第 t 个选中三元组所属的实体，应该就是实体分支在其**分组位置**上
    # 预测的那个实体。
    #
    # 由于 GT 三元组已按实体分组重排（collate.py），第 t 个三元组的所属实体
    # 可由 gt_triple_owner 给出；GT 实体序列同样按分组顺序排列，
    # 所以"三元组 t 的目标实体"= gt_triple_owner[t] 在 **GT 实体序列**中的
    # 位置上，实体分支所预测的值。
    #
    # 具体：先构造 owner(实体 id) -> GT 实体序列位置 的映射，
    # 再取实体分支在该位置的预测值作为 E_t，与 map(K_t) 比较。
    bsz_ = ti.shape[0]
    device = ti.device
    n_ent = entity_indices.shape[1]

    max_eid = int(max(
        int(gt_triple_owner.max().item()) + 1,
        int(entity_indices.max().item()) + 1 if entity_indices.numel() else 1,
    ))
    max_eid = max(max_eid, 1)

    # pos_of_owner[b, eid] = 该 eid 在 GT 实体序列中的位置（未出现则 -1）
    pos_of_owner = torch.full((bsz_, max_eid), -1, dtype=torch.long, device=device)
    if gt_entities is not None:
        for b in range(bsz_):
            row = gt_entities[b]
            for pos in range(row.shape[0]):
                e = int(row[pos])
                if e < 0:
                    break
                if pos_of_owner[b, e] < 0:
                    pos_of_owner[b, e] = pos

    owner_pos = pos_of_owner[b_idx, gt_triple_owner.clamp(min=0, max=max_eid - 1)]

    # 实体分支在该位置上的预测值
    safe_pos = owner_pos.clamp(min=0, max=max(0, n_ent - 1))
    gathered_e = entity_indices[b_idx, safe_pos]
    has_pos = (owner_pos >= 0) & (gathered_e >= 0)

    # diff = map(K_t) - E_t
    diff = (mapped - gathered_e).float()
    # 该三元组所属实体没有被实体分支选中 -> 记为不匹配（哨兵值）
    sentinel = (num_entities.clamp(min=1).float() + 1.0).unsqueeze(1)
    diff = torch.where(has_pos, diff, sentinel)
    diff = diff * (ti >= 0).float()
    sq = diff.pow(2)
    n_valid = (ti >= 0).sum(dim=1).clamp(min=1).float()
    p = num_entities.clamp(min=1).float()
    per_sample = sq.sum(dim=1) / (p.pow(2) * n_valid)
    return per_sample.mean()


def differentiable_matching_loss(
    triple_logprobs: torch.Tensor,
    entity_logprobs: torch.Tensor,
    triple_entity_ids: torch.Tensor,
    num_entities: torch.Tensor,
    gt_triple_owner: torch.Tensor,
    gt_entities: torch.Tensor,
    gt_triples: torch.Tensor,
) -> torch.Tensor:
    """Grouped, differentiable relaxation of Eq.14.

    Replace discrete predicted entity IDs with their expectations under each
    pointer distribution. Align each triple step to its owner's GT entity step,
    then average squared differences / p_b**2 over valid triple steps and batch.
    GT specifies alignment only; both compared values come from predictions.
    Under hard entity constraints the triple expectation is constant within an
    owner block, so this term primarily trains the entity pointer. This is an
    implementation choice: the paper does not specify a gradient estimator for
    discrete map/argmax. The old integer-index term had no gradient at all.
    """
    probs_k = triple_logprobs.exp()
    probs_e = entity_logprobs.exp()
    owners = triple_entity_ids.clamp(min=0).to(probs_k.dtype)
    expected_k = (probs_k * owners.unsqueeze(1)).sum(-1)
    entity_ids = torch.arange(probs_e.shape[-1], device=probs_e.device,
                              dtype=probs_e.dtype)
    expected_e = (probs_e * entity_ids).sum(-1)
    same_owner = (gt_triple_owner.unsqueeze(-1) == gt_entities.unsqueeze(1))
    same_owner = same_owner & (gt_entities.unsqueeze(1) >= 0)
    owner_position = same_owner.long().argmax(-1)
    aligned_e = expected_e.gather(1, owner_position)
    valid = (gt_triples >= 0) & (gt_triple_owner >= 0) & same_owner.any(-1)
    squared = (expected_k - aligned_e).square().masked_fill(~valid, 0.0)
    per_sample = squared.sum(-1) / valid.sum(-1).clamp(min=1)
    return (per_sample / num_entities.clamp(min=1).to(probs_k.dtype).square()).mean()


class MultiTaskLoss(nn.Module):
    """§IV-D 多任务损失。

    Args:
        w_triple: L_k 权重。
        w_entity: L_e 权重。
        w_matching: L_m 权重。
    """

    def __init__(self, w_triple: float = 1.0, w_entity: float = 1.0,
                 w_matching: float = 1.0) -> None:
        super().__init__()
        self.w_triple = w_triple
        self.w_entity = w_entity
        self.w_matching = w_matching

    def forward(
        self,
        entity_logprobs: Optional[torch.Tensor],     # [B, T_e, N_e]
        triple_logprobs: Optional[torch.Tensor],     # [B, T_k, N_t]
        entity_indices: Optional[torch.Tensor],      # [B, T_e]
        triple_indices: Optional[torch.Tensor],      # [B, T_k]
        gt_entities: Optional[torch.Tensor] = None,  # [B, T_e]
        gt_triples: Optional[torch.Tensor] = None,  # [B, T_k]
        triple_entity_ids: Optional[torch.Tensor] = None,   # [B, N_t]
        num_entities: Optional[torch.Tensor] = None,        # [B]
        gt_triple_owner: Optional[torch.Tensor] = None,     # [B, T_k]
    ) -> Tuple[torch.Tensor, dict]:
        """返回 (total_loss, 各分项的 dict)。"""
        parts = {}
        total = None

        def _acc(t: torch.Tensor) -> None:
            nonlocal total
            total = t if total is None else total + t

        # ---- L_k (Eq.12) ----
        if triple_logprobs is not None and gt_triples is not None:
            l_k = masked_cross_entropy(triple_logprobs, gt_triples)
            parts["L_k"] = l_k.detach()
            _acc(self.w_triple * l_k)
        else:
            parts["L_k"] = torch.zeros(())

        # ---- L_e (Eq.13) ----
        if entity_logprobs is not None and gt_entities is not None:
            l_e = masked_cross_entropy(entity_logprobs, gt_entities)
            parts["L_e"] = l_e.detach()
            # A disabled auxiliary objective must not create zero gradients
            # on scorer parameters (AdamW would then apply weight decay).
            if self.w_entity != 0.0:
                _acc(self.w_entity * l_e)
        else:
            parts["L_e"] = torch.zeros(())

        # ---- L_m (Eq.14) ----
        if (
            self.w_matching != 0.0
            and triple_indices is not None
            and entity_indices is not None
            and triple_entity_ids is not None
            and num_entities is not None
        ):
            if (triple_logprobs is not None and entity_logprobs is not None
                    and gt_triple_owner is not None and gt_entities is not None
                    and gt_triples is not None):
                l_m = differentiable_matching_loss(
                    triple_logprobs, entity_logprobs, triple_entity_ids,
                    num_entities, gt_triple_owner, gt_entities, gt_triples,
                )
            else:
                # Integer-only fallback is a diagnostic, not a trainable loss.
                l_m = matching_loss(
                    triple_indices, entity_indices, triple_entity_ids, num_entities,
                    gt_triple_owner=gt_triple_owner, gt_entities=gt_entities,
                )
            parts["L_m"] = l_m.detach()
            _acc(self.w_matching * l_m)
        else:
            parts["L_m"] = torch.zeros(())

        if total is None:
            total = torch.zeros(())
        parts["total"] = total.detach()
        return total, parts
