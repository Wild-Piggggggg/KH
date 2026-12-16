"""Structured Knowledge Hunter 组装模块。

把 §IV-A（嵌入）、§IV-B（Local-Global 编码 + 融合）、§IV-C（层次化 planner）
组装成一个端到端的 hunter，并提供前向接口。

数据流::

    三元组序列 --embeddings--> H0 --encoder(L, G, fusion)--> H
                                                       |
                          [HOL] 聚合 -> H_e -----------+
                                                       v
                              Hierarchical Knowledge Planner
                                                       |
                                          实体序列 E + 三元组序列 K
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple, TYPE_CHECKING

import torch
import torch.nn as nn

from .embeddings import NumericalTripleEmbedding
from .encoder import LocalGlobalEncoder, PositionalEncoding
from .planner import HierarchicalKnowledgePlanner, PlannerOutput

if TYPE_CHECKING:  # pragma: no cover
    from .pretrained_vectors import PretrainedInit


class StructuredKnowledgeHunter(nn.Module):
    """完整的 Structured Knowledge Hunter。

    Args:
        vocab_size: 词表大小。
        d_model: 模型维度（论文 RotoWire 设置为 600）。
        n_layers: encoder / decoder 层数（论文为 2）。
        n_heads: 注意力头数（论文为 2）。
        dropout: dropout（论文为 0.2）。
        n_fusion: LG 融合层数 N（Table V: 0/1/2）。
        entity_aware: 是否启用 entity-aware local mask（False = plain transformer）。
        fusion_mode: ``parallel`` / ``cascade``。
        planner_mode: ``constrained`` / ``unconstrained``。
        pretrained_init: 可选的预训练语义初始化（仅影响 embedding 表的初值，
            表本身仍然参与训练）。None = 论文设定的随机初始化。
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 300,
        n_layers: int = 2,
        n_heads: int = 2,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.2,
        n_fusion: int = 1,
        entity_aware: bool = True,
        fusion_mode: str = "parallel",
        planner_mode: str = "constrained",
        n_value_buckets: int = 32,
        max_steps: int = 128,
        entity_stop_threshold: Optional[float] = None,
        pretrained_init: Optional["PretrainedInit"] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        self.embedding = NumericalTripleEmbedding(
            vocab_size=vocab_size, d_model=d_model,
            n_value_buckets=n_value_buckets,
            pretrained_init=pretrained_init,
        )
        self.pos_encoding = PositionalEncoding(d_model)
        self.encoder = LocalGlobalEncoder(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            n_fusion=n_fusion,
            entity_aware=entity_aware,
            fusion_mode=fusion_mode,
        )
        self.planner = HierarchicalKnowledgePlanner(
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            mode=planner_mode,
            max_steps=max_steps,
            entity_stop_threshold=entity_stop_threshold,
        )

    # ------------------------------------------------------------------
    def encode(
        self,
        entity_ids: torch.Tensor,
        attr_ids: torch.Tensor,
        value_ids: torch.Tensor,
        type_ids: torch.Tensor,
        bucket_ids: torch.Tensor,
        struct_entity_ids: torch.Tensor,
        triple_pad_mask: torch.Tensor,
    ) -> torch.Tensor:
        """§IV-A + §IV-B：三元组嵌入 -> Local-Global 融合表示。

        Returns:
            [B, T, d_model]
        """
        h0 = self.embedding(entity_ids, attr_ids, value_ids, type_ids, bucket_ids)
        h0 = self.pos_encoding(h0)
        h = self.encoder(
            h0,
            entity_ids=struct_entity_ids,
            pad_mask=triple_pad_mask,
        )
        # padding 位置清零，避免影响 attention softmax
        h = h.masked_fill(triple_pad_mask.unsqueeze(-1), 0.0)
        return h

    # ------------------------------------------------------------------
    def forward(
        self,
        batch,
        with_targets: bool = True,
    ) -> PlannerOutput:
        """训练前向（teacher forcing）。"""
        h = self.encode(
            batch.entity_ids, batch.attr_ids, batch.value_ids,
            batch.type_ids, batch.bucket_ids, batch.struct_entity_ids,
            batch.triple_pad_mask,
        )
        # 把三元组所属实体 id 注入 planner（constrained 模式需要）
        self.planner._triple_entity_ids = batch.triple_entity_ids
        self.planner._hol_positions = batch.hol_positions

        gt_ent = batch.gt_entities if with_targets and self.planner.mode != "entity_state_only" else None
        gt_tri = batch.gt_triples if with_targets else None

        return self.planner(
            h=h,
            hol_positions=batch.hol_positions,
            entity_pad_mask=batch.entity_pad_mask,
            triple_pad_mask=batch.triple_pad_mask,
            gt_entities=gt_ent,
            gt_triples=gt_tri,
        )

    # ------------------------------------------------------------------
    @torch.no_grad()
    def decode(
        self,
        batch,
        beam_size: int = 1,
        max_entity_steps: Optional[int] = None,
        max_triple_steps: Optional[int] = None,
        entity_budget: Optional[torch.Tensor] = None,
        max_entities: Optional[int] = None,
        triples_per_entity: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """推理：贪心或 beam 解码。

        Args:
            max_entity_steps: 实体序列最大步数（None = 候选实体数上限）。
            max_triple_steps: 三元组序列最大步数（None = 不限制）。
            entity_budget: 逐样本的实体停止阈值（[B]），选中实体的概率
                低于该值时停止选实体。
            max_entities: 最多选多少个实体（硬上限）。
            triples_per_entity: 每个实体最多取多少个三元组（组内 top-k）。

        Returns:
            (entity_indices [B, Te], triple_indices [B, Tk])
        """
        h = self.encode(
            batch.entity_ids, batch.attr_ids, batch.value_ids,
            batch.type_ids, batch.bucket_ids, batch.struct_entity_ids,
            batch.triple_pad_mask,
        )
        self.planner._triple_entity_ids = batch.triple_entity_ids
        self.planner._hol_positions = batch.hol_positions

        if self.planner.mode == "triple_only":
            tri_idx = self.planner.decode_triple_only(
                h, batch.hol_positions, batch.entity_pad_mask, batch.triple_pad_mask,
                beam_size=beam_size, max_steps=max_triple_steps,
            )
            # Entity metrics are derived from emitted triples, never from a selector.
            owners = batch.triple_entity_ids.gather(1, tri_idx.clamp(min=0))
            owners = owners.masked_fill(tri_idx < 0, -1)
            rows = [torch.unique(row[row >= 0]) for row in owners]
            ent_idx = torch.full((h.shape[0], max((r.numel() for r in rows), default=0)),
                                 -1, dtype=torch.long, device=h.device)
            for b, row in enumerate(rows):
                ent_idx[b, :row.numel()] = row
            return ent_idx, tri_idx

        if self.planner.mode in ("entity_state_only", "entity_joint"):
            return self.planner.decode_entity_latent(
                h, batch.hol_positions, batch.entity_pad_mask, batch.triple_pad_mask,
                beam_size=beam_size, max_steps=max_triple_steps, max_entities=max_entities,
            )

        if self.planner.mode == "eq11_global":
            return self.planner.decode_eq11_global(
                h, batch.hol_positions, batch.entity_pad_mask, batch.triple_pad_mask,
                beam_size=beam_size, max_steps=max_triple_steps, max_entities=max_entities,
            )

        if beam_size > 1:
            # beam_decode 返回 (tri_indices, total_logprob)；实体序列已由
            # 内部贪心确定，这里需要一并返回给评测端做层级诊断。
            # 关键：实体序列必须与 beam 用的是**同一套**（同一 entity_budget），
            # 否则 beam 内的实体约束会锁在错误的实体上。
            tri_idx, _logp = self.planner.beam_decode(
                h=h,
                hol_positions=batch.hol_positions,
                entity_pad_mask=batch.entity_pad_mask,
                triple_pad_mask=batch.triple_pad_mask,
                beam_size=beam_size,
                max_steps=max_triple_steps,
                entity_budget=entity_budget,
                max_entities=max_entities,
                triples_per_entity=triples_per_entity,
            )
            # 实体序列：贪心重跑一次，保证与 beam 使用同一套实体候选
            ent_idx, _, _, _ = self.planner.greedy_decode(
                h=h,
                hol_positions=batch.hol_positions,
                entity_pad_mask=batch.entity_pad_mask,
                triple_pad_mask=batch.triple_pad_mask,
                max_entity_steps=max_entity_steps,
                max_triple_steps=1,
                entity_budget=entity_budget,
                max_entities=max_entities,
                triples_per_entity=triples_per_entity,
            )
            return ent_idx, tri_idx

        ent_idx, tri_idx, _, _ = self.planner.greedy_decode(
            h=h,
            hol_positions=batch.hol_positions,
            entity_pad_mask=batch.entity_pad_mask,
            triple_pad_mask=batch.triple_pad_mask,
            max_entity_steps=max_entity_steps,
            max_triple_steps=max_triple_steps,
            entity_budget=entity_budget,
            max_entities=max_entities,
            triples_per_entity=triples_per_entity,
        )
        return ent_idx, tri_idx

    # ------------------------------------------------------------------
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
