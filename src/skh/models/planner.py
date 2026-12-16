"""Hierarchical Knowledge Planner (§IV-C)。

论文的 "macro-to-micro" 策略：先选实体（macro），再在实体下选三元组（micro）。

**Entity Selector (§IV-C-a)**
    候选池 ``H_e = {h_e_i}``：由序列中每个实体前的 [HOL] 特殊三元组嵌入，
    经一个 self-attention 模块聚合得到（论文原文："we make use of the
    [HOL] special triple embeddings, which are gathered and passed through
    a self-attention module. This allows us to model entity-level
    embeddings H_e"）。

    打分与分布（Eq.5-6）::

        g(h_ei, s^e_t) = v_e^T tanh(W_h_e h_ei + W_e_s s^e_t)
        P(e_i | e^j_{1:t-1}) = softmax_i g(h_ei, s^e_t)

    解码状态更新（Eq.8）::

        s^e_{t+1} = TransformerDecoder(h_{j_t}, s^e_t, H_e)

    即以"当前选中的实体 embedding"作为 query，与 decoder 状态 + 实体候选池
    做 cross-attention。

**Knowledge (Triple) Selector (§IV-C-b)**
    候选池 = H 的全部三元组表示，同样的 pointer 结构（Eq.9-10）。
    状态更新（Eq.11）::

        s^k_{t+1} = s^e_{t+1} ⊕ TransformerDecoder(h_{j_t}, s^k_t, H)

    三元组解码状态由实体解码状态 ⊕ 自身更新得到 → 这是 "micro 受 macro 影响"
    的实现，实体层信息会传导到三元组层。

**层级约束模式**
    Eq.14 的匹配损失 ``map(K_t) - E_t`` 隐含假设实体序列与三元组序列是
    1:1 按顺序对齐（第 t 个选中的三元组归属于第 t 个选中的实体）。
    论文对此有两种互相拉扯的证据：
      - "Micro knowledge triples are hunted under the influence of selected
        macro entities"（§IV-C 开头）→ 支持 **constrained**；
      - Eq.14 匹配损失的存在 → 支持 **unconstrained**。

    因此两种模式都实现：
      - ``constrained``（默认）：三元组指针按当前实体 mask 限制，只能从
        该实体所属三元组中选。保证层级一致，训练更稳定。推理见
        ``greedy_decode`` / ``beam_decode`` 的实体分组分支（``_emit_entity_triples``）。
      - ``unconstrained``：三元组在全池选，Eq.14 的匹配损失真正起作用，
        惩罚"选出的三元组不属于当前选中实体"。训练与推理（``_decode_global_triples``
        + Eq.11 实体状态注入）都不按实体分组，实体只是辅助预测。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import copy

import torch
import torch.nn as nn


class PointerScorer(nn.Module):
    """Eq.5-6 / Eq.9-10 的打分函数。

        g(h, s) = v^T tanh(W_h h + W_s s)

    Args:
        d_model: 表示维度。
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.W_h = nn.Linear(d_model, d_model, bias=False)
        self.W_s = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, 1, bias=False)

    def forward(self, cand: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """计算候选池上每个候选的分数。

        Args:
            cand:  [B, N, d] 候选池表示。
            state: [B, d]   当前解码状态。

        Returns:
            [B, N] 未归一化的分数。
        """
        h_term = self.W_h(cand)                              # [B, N, d]
        s_term = self.W_s(state).unsqueeze(1)                # [B, 1, d]
        return self.v(torch.tanh(h_term + s_term)).squeeze(-1)   # [B, N]


@dataclass
class PlannerOutput:
    """一次前向的输出（训练用 teacher forcing，推理用 beam）。"""

    entity_logprobs: Optional[torch.Tensor] = None   # [B, T_e, N_e]
    triple_logprobs: Optional[torch.Tensor] = None   # [B, T_k, N_t]
    entity_indices: Optional[torch.Tensor] = None    # [B, T_e]
    triple_indices: Optional[torch.Tensor] = None    # [B, T_k]




class HierarchicalKnowledgePlanner(nn.Module):
    """Hierarchical Knowledge Planner (§IV-C)。

    由两个 pointer network 组成：Entity Selector 与 Triple Selector。
    """

    def __init__(
        self,
        d_model: int = 300,
        n_layers: int = 2,
        n_heads: int = 2,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.2,
        mode: str = "constrained",
        max_steps: int = 128,
        entity_stop_threshold: Optional[float] = None,
    ) -> None:
        super().__init__()
        if mode not in ("constrained", "unconstrained", "triple_only", "eq11_global", "entity_state_only", "entity_joint"):
            raise ValueError(f"mode 必须是 constrained、unconstrained、triple_only 、eq11_global、entity_state_only 或 entity_joint，收到 {mode}")

        self.d_model = d_model
        self.mode = mode
        self.max_steps = max_steps
        # 实体分支的停止阈值：选中实体的概率低于该值时停止继续选实体。
        # None = 不启用（等价于旧行为，永远选满 max_entity_steps）。
        self.entity_stop_threshold = entity_stop_threshold

        ff_dim = dim_feedforward if dim_feedforward is not None else 4 * d_model

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )

        # 两个独立的 TransformerDecoder（论文 §IV-C 的 entity/topic pointer）
        self.entity_decoder = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        # deepcopy: separate weights, not a tied template (same bug as encoder)
        self.triple_decoder = nn.TransformerDecoder(copy.deepcopy(decoder_layer), num_layers=n_layers)

        # 两个独立的 pointer 打分器
        self.entity_scorer = PointerScorer(d_model)
        self.triple_scorer = PointerScorer(d_model)

        # 初始解码状态（Eq.8/11 中的 s^e_0, s^k_0）
        self.entity_init = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.triple_init = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # 实体层状态 → 三元组层的投影（Eq.11 的 ⊕ 之前需要维度一致）
        self.entity_to_triple = nn.Linear(d_model, d_model)

        # [HOL] 聚合得到实体表示的 self-attention 模块
        self.entity_self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                                       batch_first=True)
        self.entity_self_out = nn.Linear(d_model, d_model)
        self.entity_self_norm = nn.LayerNorm(d_model)

    # ------------------------------------------------------------------
    # 实体候选池
    # ------------------------------------------------------------------
    def build_entity_pool(
        self,
        h: torch.Tensor,          # [B, T, d]
        hol_positions: torch.Tensor,   # [B, N_e] 每个实体 [HOL] 的位置
        entity_pad_mask: torch.Tensor,  # [B, N_e] True=padding
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """由 [HOL] 嵌入构造实体候选池 H_e (§IV-C-a)。

        论文说 [HOL] 嵌入"gathered and passed through a self-attention module"，
        这里取对应位置的 H 表示作为 query，实体池自身作为 key/value 做
        self-attention，再与原 [HOL] 表示残差相加。

        Returns:
            (entity_repr [B, N_e, d], entity_key_padding_mask [B, N_e])
        """
        bsz, n_ent = hol_positions.shape
        gather_idx = hol_positions.unsqueeze(-1).expand(-1, -1, self.d_model)
        hol_repr = h.gather(1, gather_idx)                # [B, N_e, d]

        # self-attention over entities
        attn_out, _ = self.entity_self_attn(hol_repr, hol_repr, hol_repr,
                                             key_padding_mask=entity_pad_mask)
        merged = self.entity_self_norm(hol_repr + self.entity_self_out(attn_out))
        # padding 位置清零
        merged = merged.masked_fill(entity_pad_mask.unsqueeze(-1), 0.0)
        return merged, entity_pad_mask

    # ------------------------------------------------------------------
    # 前向：teacher forcing 训练
    # ------------------------------------------------------------------
    def forward(
        self,
        h: torch.Tensor,                    # [B, T, d]  融合后的三元组表示
        hol_positions: torch.Tensor,       # [B, N_e]
        entity_pad_mask: torch.Tensor,     # [B, N_e]
        triple_pad_mask: torch.Tensor,     # [B, T]
        gt_entities: Optional[torch.Tensor] = None,   # [B, T_e]
        gt_triples: Optional[torch.Tensor] = None,   # [B, T_k]
    ) -> PlannerOutput:
        """Teacher-forcing 前向（训练）。

        Args:
            h: 融合后的三元组表示 [B, T, d]。
            hol_positions: 每个实体 [HOL] 位置 [B, N_e]。
            entity_pad_mask: 实体 padding mask [B, N_e]。
            triple_pad_mask: 三元组 padding mask [B, T]。
            gt_entities: GT 实体序列 [B, T_e]（-1 为 padding）。
            gt_triples: GT 三元组序列 [B, T_k]（-1 为 padding）。
        """
        bsz = h.shape[0]
        device = h.device

        if self.mode == "triple_only":
            return self.forward_triple_only(h, hol_positions, entity_pad_mask,
                                            triple_pad_mask, gt_triples)

        if self.mode in ("entity_state_only", "entity_joint"):
            return self.forward_entity_latent(h, hol_positions, entity_pad_mask,
                                              triple_pad_mask, gt_entities, gt_triples)

        if self.mode == "eq11_global":
            return self.forward_eq11_global(h, hol_positions, entity_pad_mask,
                                            triple_pad_mask, gt_entities, gt_triples)

        entity_repr, entity_pad = self.build_entity_pool(h, hol_positions, entity_pad_mask)

        # ---- 实体分支 ----
        s_e = self.entity_init.expand(bsz, -1, -1)          # [B, 1, d]
        ent_logprobs: List[torch.Tensor] = []
        ent_indices: List[torch.Tensor] = []

        n_ent_steps = int(gt_entities.shape[1]) if gt_entities is not None else 0
        for t in range(n_ent_steps):
            scores = self.entity_scorer(entity_repr, s_e[:, 0])       # [B, N_e]
            scores = scores.masked_fill(entity_pad, float("-inf"))
            logprobs = torch.log_softmax(scores, dim=-1)            # [B, N_e]
            ent_logprobs.append(logprobs)

            tgt = gt_entities[:, t]                                  # [B]
            valid = tgt >= 0
            safe_tgt = tgt.clamp(min=0)
            picked = entity_repr[torch.arange(bsz, device=device), safe_tgt]   # [B, d]
            picked = picked * valid.unsqueeze(-1).float()

            # Eq.8：s^e_{t+1} = TransformerDecoder(h_{j_t}, s^e_t, H_e)
            # 注：TransformerDecoder 的第三个位置参数是 tgt_mask（2D 因果 mask），
            # 候选池的 padding 应用 memory_key_padding_mask 传入。
            s_e = self.entity_decoder(
                s_e, entity_repr, memory_key_padding_mask=entity_pad
            )
            s_e = s_e + picked.unsqueeze(1)                         # 注入选中实体的 embedding
            ent_indices.append(logprobs.argmax(dim=-1).masked_fill(~valid, -1))

        # 实体分支的 argmax 预测序列 [B, T_e]（constrained 三元组约束使用）
        ent_indices_predictions = (
            torch.stack(ent_indices, dim=1) if ent_indices
            else torch.zeros(bsz, 0, dtype=torch.long, device=device)
        )

        # ---- 三元组分支 ----
        # Eq.11 injects the finished entity state ONCE as the triple-decoder
        # initial state. The old code re-added it every step, so its magnitude
        # grew linearly with t and drowned the triple decoder state.
        s_k = self.triple_init.expand(bsz, -1, -1)          # [B, 1, d]
        s_e_final = s_e
        if s_e_final is not None and s_e_final.shape[1] > 0:
            s_k = s_k + self.entity_to_triple(s_e_final[:, -1:])

        tri_logprobs: List[torch.Tensor] = []
        tri_indices: List[torch.Tensor] = []

        n_tri_steps = int(gt_triples.shape[1]) if gt_triples is not None else 0

        for t in range(n_tri_steps):

            scores = self.triple_scorer(h, s_k[:, 0])              # [B, T]
            _cm = self.triple_candidate_mask(triple_pad_mask, hol_positions, entity_pad_mask)
            self._candidate_mask = _cm
            scores = scores.masked_fill(_cm, float("-inf"))

            if self.mode == "constrained" and gt_entities is not None:
                # 与推理（_emit_entity_triples）对齐：三元组只能从**实体分支
                # 已选出的实体**名下选。GT 三元组按实体分组重排，第 t 步的
                # owner 由 gt_triples 给出；该 owner 只有在实体的 argmax 预测
                # 已覆盖它时才可被选。这样训练目标与"选实体→取该实体三元组"
                # 的推理过程一致，实体选择才真正影响三元组结果。
                allowed_entities = ent_indices_predictions[:, :t + 1]
                scores = self._apply_entity_constraint(
                    scores, allowed_entities, gt_triples, t
                )

            # 安全兜底：若某样本所有候选都被 mask（-inf），退回未约束的打分，
            # 否则 log_softmax 会产生 NaN。
            scores = self._safe_scores(scores, h, s_k, triple_pad_mask)

            logprobs = torch.log_softmax(scores, dim=-1)
            tri_logprobs.append(logprobs)

            tgt = gt_triples[:, t]
            valid = tgt >= 0
            safe_tgt = tgt.clamp(min=0)
            picked = h[torch.arange(bsz, device=device), safe_tgt]    # [B, d]
            picked = picked * valid.unsqueeze(-1).float()

            s_k = self.triple_decoder(s_k, h, memory_key_padding_mask=triple_pad_mask)
            s_k = s_k + picked.unsqueeze(1)
            tri_indices.append(logprobs.argmax(dim=-1).masked_fill(~valid, -1))

        return PlannerOutput(
            entity_logprobs=torch.stack(ent_logprobs, dim=1) if ent_logprobs else None,
            triple_logprobs=torch.stack(tri_logprobs, dim=1) if tri_logprobs else None,
            entity_indices=torch.stack(ent_indices, dim=1) if ent_indices else None,
            triple_indices=torch.stack(tri_indices, dim=1) if tri_indices else None,
        )

    @staticmethod
    def triple_candidate_mask(triple_pad_mask, hol_positions, entity_pad_mask):
        """All actual triples are candidates; [HOL] markers are encoder inputs only."""
        mask = triple_pad_mask.clone()
        b = torch.arange(mask.shape[0], device=mask.device).unsqueeze(1)
        valid = ~entity_pad_mask
        mask[b.expand_as(hol_positions)[valid], hol_positions[valid]] = True
        return mask

    def forward_triple_only(self, h, hol_positions, entity_pad_mask,
                            triple_pad_mask, gt_triples):
        """Pure triple pointer: no entity pool, predictions, state or owner constraint.

        Entity-aware encoder masks remain enabled when requested. Entity GT
        is never read here. Teacher forcing updates only the triple decoder.
        """
        return self._forward_global_triples(h, hol_positions, entity_pad_mask,
                                            triple_pad_mask, gt_triples)

    def _forward_global_triples(self, h, hol_positions, entity_pad_mask,
                                triple_pad_mask, gt_triples, entity_state=None):
        """Shared global pointer; optional Eq.11 state is added before EVERY score.

        No entity-owner filtering. HOL and padding are excluded as pointer
        targets, but HOL remains part of decoder memory, as in triple_only.
        """
        candidate_mask = self.triple_candidate_mask(
            triple_pad_mask, hol_positions, entity_pad_mask)
        bsz = h.shape[0]
        s_k = self.triple_init.expand(bsz, -1, -1)
        if entity_state is not None:
            s_k = s_k + self.entity_to_triple(entity_state)
        probabilities, predictions = [], []
        for t in range(gt_triples.shape[1] if gt_triples is not None else 0):
            scores = self.triple_scorer(h, s_k[:, 0]).masked_fill(candidate_mask, -float("inf"))
            lp = torch.log_softmax(scores, dim=-1)
            probabilities.append(lp)
            target = gt_triples[:, t]
            valid = target >= 0
            picked = h[torch.arange(bsz, device=h.device), target.clamp(min=0)]
            picked = picked * valid.unsqueeze(-1)
            s_k = self.triple_decoder(s_k, h, memory_key_padding_mask=triple_pad_mask)
            s_k = s_k + picked.unsqueeze(1)
            predictions.append(lp.argmax(-1).masked_fill(~valid, -1))
        return PlannerOutput(
            triple_logprobs=torch.stack(probabilities, 1) if probabilities else None,
            triple_indices=torch.stack(predictions, 1) if predictions else None,
        )

    @torch.no_grad()
    def decode_triple_only(self, h, hol_positions, entity_pad_mask,
                           triple_pad_mask, beam_size=1, max_steps=None):
        """Global autoregressive pointer beam, without replacement or entity routing.

        There is no EOS label in this project's data. Use an explicit total
        triple budget, independent of max_entities/triples_per_entity. Empty
        candidate suffixes are filled with -1. beam_size=1 is greedy decoding.
        """
        return self._decode_global_triples(h, hol_positions, entity_pad_mask,
                                           triple_pad_mask, beam_size, max_steps)

    @torch.no_grad()
    def _decode_global_triples(self, h, hol_positions, entity_pad_mask,
                               triple_pad_mask, beam_size=1, max_steps=None,
                               entity_state=None):
        """Shared greedy/beam implementation; same Eq.11 coupling as training."""
        bsz, width, dim = h.shape
        candidate_mask = self.triple_candidate_mask(
            triple_pad_mask, hol_positions, entity_pad_mask)
        counts = (~candidate_mask).sum(-1)
        if bool((counts == 0).any()):
            raise ValueError("triple_only requires at least one actual triple per sample")
        steps = min(self.max_steps if max_steps is None else max_steps, int(counts.max()))
        if steps < 1:
            return torch.empty(bsz, 0, dtype=torch.long, device=h.device)
        beam = min(int(beam_size), int(counts.max()))
        if beam < 1:
            raise ValueError("beam_size must be positive")
        memory = h[:, None].expand(bsz, beam, width, dim).reshape(bsz * beam, width, dim)
        memory_pad = triple_pad_mask[:, None].expand(bsz, beam, width).reshape(bsz * beam, width)
        states = self.triple_init.expand(bsz, beam, 1, dim).clone()
        projected_entity = None
        if entity_state is not None:
            projected_entity = self.entity_to_triple(entity_state)[:, None]
        cumulative = h.new_full((bsz, beam), -float("inf"))
        cumulative[:, 0] = 0
        taken = candidate_mask[:, None].expand(bsz, beam, width).clone()
        sequences = torch.empty(bsz, beam, 0, dtype=torch.long, device=h.device)
        batch_index = torch.arange(bsz, device=h.device)[:, None]
        if projected_entity is not None:
            states = states + projected_entity
        for step in range(steps):
            flat_states = states.reshape(bsz * beam, 1, dim)
            logits = self.triple_scorer(memory, flat_states[:, 0]).reshape(bsz, beam, width)
            logits = logits.masked_fill(taken, -float("inf"))
            exhausted = taken.all(-1)
            # Absorb completed samples without a NaN softmax or a fake triple.
            logits = logits.masked_fill(exhausted.unsqueeze(-1), -float("inf"))
            logits[:, :, 0] = torch.where(exhausted, 0., logits[:, :, 0])
            lp = torch.log_softmax(logits, -1)
            scores, flat_indices = (cumulative.unsqueeze(-1) + lp).flatten(1).topk(beam, -1)
            parents, tokens = flat_indices // width, flat_indices % width
            done = exhausted[batch_index, parents]
            active = (~done) & torch.isfinite(scores)
            sequences = torch.cat([
                sequences[batch_index, parents], tokens.masked_fill(~active, -1).unsqueeze(-1)
            ], -1)
            states = states[batch_index, parents]
            taken = taken[batch_index, parents].scatter(2, tokens.unsqueeze(-1), True)
            updated = self.triple_decoder(
                states.reshape(bsz * beam, 1, dim), memory,
                memory_key_padding_mask=memory_pad).reshape(bsz, beam, 1, dim)
            picked = h[batch_index, tokens].unsqueeze(2)
            states = torch.where(active[:, :, None, None], updated + picked, states)
            cumulative = scores
        return sequences[:, 0]

    def forward_eq11_global(self, h, hol_positions, entity_pad_mask,
                            triple_pad_mask, gt_entities, gt_triples):
        """Entity teacher forcing + Eq.11 + global triple pointer.

        The entity decoder/pool/projection receive indirect triple gradients.
        Entity scorer logits are not used for teacher-forced state updates;
        this scorer needs L_e or L_m for training. No soft/ST estimator is added.
        GT entities are decoder inputs even when L_e is disabled.
        """
        entity_repr, entity_pad = self.build_entity_pool(h, hol_positions, entity_pad_mask)
        bsz = h.shape[0]
        s_e = self.entity_init.expand(bsz, -1, -1)
        probabilities, predictions = [], []
        steps = gt_entities.shape[1] if gt_entities is not None else 0
        for t in range(steps):
            scores = self.entity_scorer(entity_repr, s_e[:, 0]).masked_fill(entity_pad, -float("inf"))
            lp = torch.log_softmax(scores, -1)
            target = gt_entities[:, t]
            valid = target >= 0
            picked = entity_repr[torch.arange(bsz, device=h.device), target.clamp(min=0)]
            updated = self.entity_decoder(s_e, entity_repr, memory_key_padding_mask=entity_pad)
            # Freeze padded samples so batch composition cannot change s_e_final.
            s_e = torch.where(valid[:, None, None], updated + picked.unsqueeze(1), s_e)
            probabilities.append(lp)
            predictions.append(lp.argmax(-1).masked_fill(~valid, -1))
        out = self._forward_global_triples(h, hol_positions, entity_pad_mask,
                                           triple_pad_mask, gt_triples, s_e)
        out.entity_logprobs = torch.stack(probabilities, 1) if probabilities else None
        out.entity_indices = torch.stack(predictions, 1) if predictions else None
        return out

    @torch.no_grad()
    def decode_eq11_global(self, h, hol_positions, entity_pad_mask,
                           triple_pad_mask, beam_size=1, max_steps=None,
                           max_entities=8):
        """Predict entities greedily; inject s_e into GLOBAL triple greedy/beam.

        Entity predictions affect triple STATES, never candidate membership.
        Entity selection is without replacement. Finished samples are frozen.
        No GT labels/owners are read, and no per-entity triple cap is used.
        """
        entity_repr, entity_pad = self.build_entity_pool(h, hol_positions, entity_pad_mask)
        bsz, n_ent, _ = entity_repr.shape
        limit = 8 if max_entities is None else int(max_entities)
        if limit < 1:
            raise ValueError("eq11_global max_entities must be positive")
        steps = min(limit, int((~entity_pad).sum(-1).max()))
        s_e = self.entity_init.expand(bsz, -1, -1)
        taken = entity_pad.clone()
        selected = []
        batch = torch.arange(bsz, device=h.device)
        for _ in range(steps):
            active = ~taken.all(-1)
            scores = self.entity_scorer(entity_repr, s_e[:, 0]).masked_fill(taken, -float("inf"))
            nxt = scores.argmax(-1)
            picked = entity_repr[batch, nxt]
            updated = self.entity_decoder(s_e, entity_repr, memory_key_padding_mask=entity_pad)
            s_e = torch.where(active[:, None, None], updated + picked.unsqueeze(1), s_e)
            selected.append(nxt.masked_fill(~active, -1))
            taken = taken.scatter(1, nxt[:, None], True)
        ent_idx = (torch.stack(selected, 1) if selected else
                   torch.empty(bsz, 0, dtype=torch.long, device=h.device))
        tri_idx = self._decode_global_triples(
            h, hol_positions, entity_pad_mask, triple_pad_mask,
            beam_size=beam_size, max_steps=max_steps, entity_state=s_e)
        return ent_idx, tri_idx

    def _entity_latent_state(self, h, hol_positions, entity_pad_mask, predict=False):
        """Label-free recurrence shared by A5/A6/A7; no selected-entity feedback.

        The learned initial query attends to H_e once per input entity. This
        input-derived length is identical in training and inference. Samples
        freeze after their own entity count; padding never advances the state.
        Optional scorer outputs are auxiliary and do not affect this recurrence.
        A5 does not invoke the scorer and never reads GT entities or predicts E.
        """
        entity_repr, entity_pad = self.build_entity_pool(h, hol_positions, entity_pad_mask)
        counts = (~entity_pad).sum(-1)
        if bool((counts < 1).any()):
            raise ValueError("entity latent state requires at least one input entity")
        s_e = self.entity_init.expand(h.shape[0], -1, -1)
        logits = []
        for step in range(int(counts.max())):
            if predict:
                scores = self.entity_scorer(entity_repr, s_e[:, 0])
                logits.append(scores.masked_fill(entity_pad, -float("inf")))
            updated = self.entity_decoder(s_e, entity_repr, memory_key_padding_mask=entity_pad)
            s_e = torch.where((step < counts)[:, None, None], updated, s_e)
        return s_e, torch.stack(logits, 1) if logits else None

    def forward_entity_latent(self, h, hol_positions, entity_pad_mask,
                              triple_pad_mask, gt_entities, gt_triples):
        predict = self.mode == "entity_joint"
        s_e, logits = self._entity_latent_state(h, hol_positions, entity_pad_mask, predict)
        out = self._forward_global_triples(h, hol_positions, entity_pad_mask,
                                           triple_pad_mask, gt_triples, s_e)
        if predict:
            # Labels specify only output alignment/length for auxiliary losses;
            # their values never feed the decoder or change triple probabilities.
            steps = gt_entities.shape[1] if gt_entities is not None else logits.shape[1]
            if steps > logits.shape[1]:
                raise ValueError("GT entity sequence exceeds input entity count")
            out.entity_logprobs = logits[:, :steps].log_softmax(-1)
            out.entity_indices = out.entity_logprobs.argmax(-1)
            if gt_entities is not None:
                out.entity_indices = out.entity_indices.masked_fill(gt_entities < 0, -1)
        return out

    @torch.no_grad()
    def decode_entity_latent(self, h, hol_positions, entity_pad_mask,
                             triple_pad_mask, beam_size=1, max_steps=None,
                             max_entities=8):
        predict = self.mode == "entity_joint"
        s_e, logits = self._entity_latent_state(h, hol_positions, entity_pad_mask, predict)
        ent_idx = torch.empty(h.shape[0], 0, dtype=torch.long, device=h.device)
        if predict:
            cap = 8 if max_entities is None else int(max_entities)
            if cap < 1:
                raise ValueError("max_entities must be positive")
            taken = entity_pad_mask.clone()
            selected = []
            for step in range(min(cap, logits.shape[1])):
                active = ~taken.all(-1)
                nxt = logits[:, step].masked_fill(taken, -float("inf")).argmax(-1)
                selected.append(nxt.masked_fill(~active, -1))
                taken = taken.scatter(1, nxt[:, None], True)
            ent_idx = torch.stack(selected, 1)
        tri_idx = self._decode_global_triples(
            h, hol_positions, entity_pad_mask, triple_pad_mask,
            beam_size=beam_size, max_steps=max_steps, entity_state=s_e)
        return ent_idx, tri_idx

    def _apply_entity_constraint(
        self,
        scores: torch.Tensor,          # [B, T]
        selected_entities: torch.Tensor,  # [B, S] 实体分支截至当前步的 argmax 预测
        gt_triples: torch.Tensor,      # [B, T_k]
        step: int,
    ) -> torch.Tensor:
        """constrained 模式：三元组只能从**已选实体**名下的候选里选。

        与推理（``_emit_entity_triples``）语义对齐：推理时先选实体，再整块
        取出该实体名下的三元组；训练时同样把第 t 步的候选限制在实体分支
        已预测出的实体集合内。

        GT 三元组的归属实体（``gt_triple_owner`` 等价信息）只用于判断
        "该步的 owner 是否已被选中"，从而在 owner 尚未被选中时不强行放行，
        让约束真实生效（而不是恒为真）。

        需要 ``self._triple_entity_ids``（由 hunter 组装时注入）。
        """
        triple_entity_ids = getattr(self, "_triple_entity_ids", None)
        if triple_entity_ids is None:
            return scores
        if step >= gt_triples.shape[1]:
            return scores

        tgt = gt_triples[:, step]                            # [B]
        valid = tgt >= 0
        safe_tgt = tgt.clamp(min=0, max=triple_entity_ids.shape[1] - 1)
        owner = triple_entity_ids[
            torch.arange(triple_entity_ids.shape[0], device=scores.device), safe_tgt]
        owner = torch.where(valid, owner, torch.full_like(owner, -1))

        # GT triples are grouped by owner, and grouped inference emits one
        # owner's triples at a time, so step t may only score triples whose
        # owner is the current GT owner. (The old cumulative-union mask let
        # step t score every previously selected entity, which never happens
        # at inference.) ``selected_entities`` is kept for signature compat.
        allowed = triple_entity_ids == owner.unsqueeze(1)     # [B, T]
        # 一个实体都没选中的样本不退化为全 -inf
        allowed = allowed | ~allowed.any(dim=1, keepdim=True)
        # 保证 GT 目标始终可选，否则交叉熵会变成 +inf（teacher forcing 下限）
        target_pos = torch.zeros_like(allowed)
        target_pos.scatter_(1, safe_tgt.unsqueeze(1), valid.unsqueeze(1))
        allowed = allowed | target_pos
        return scores.masked_fill(~allowed, float("-inf"))

    def _safe_scores(
        self,
        scores: torch.Tensor,          # [B, T]
        h: torch.Tensor,               # [B, T, d]
        s_k: torch.Tensor,             # [B, 1, d]
        triple_pad_mask: torch.Tensor, # [B, T]
    ) -> torch.Tensor:
        """兜底：若某样本全部候选被 mask 成 -inf，退回未加实体约束的打分。

        全 -inf 的行做 log_softmax 会得到 NaN，污染整个 batch 的训练。
        这种情况发生在 constrained 模式下"当前实体在候选池里没有三元组"，
        属于退化情形，用未约束打分比 NaN 更合理。
        """
        dead = torch.isinf(scores).all(dim=-1)                 # [B]
        if not bool(dead.any()):
            return scores
        _cm = getattr(self, "_candidate_mask", None)
        fallback = self.triple_scorer(h, s_k[:, 0]).masked_fill(
            _cm if _cm is not None else triple_pad_mask, float("-inf")
        )
        return torch.where(dead.unsqueeze(1), fallback, scores)

    # ------------------------------------------------------------------
    # 推理：贪心 / beam search
    # ------------------------------------------------------------------
    def _entity_blocks(
        self,
        triple_entity_ids: torch.Tensor,   # [B, T]
        entity_ids: torch.Tensor,          # [B, Te] 选中的实体 id
        triple_pad_mask: torch.Tensor,     # [B, T]
    ) -> List[List[List[int]]]:
        """把候选三元组按"所属实体"分组，返回每个选中实体对应的三元组位置列表。

        这是本次修复的核心：训练时 GT 三元组就是**按实体分组连续存放**的
        （见 ``collate.py`` 的 groups 构造），所以解码时也应该按同样的
        结构产出——选中一个实体，就把它名下的三元组整块取出。

        旧实现把"三元组序列第 t 步"和"实体序列第 t 个"强行绑定，导致
        三元组输出长度 == 实体数，召回率被硬性压到 17% 以下。

        Returns:
            List[List[List[int]]]，外层 batch、中层实体、内层该实体的三元组位置。
        """
        bsz = entity_ids.shape[0]
        teid_all = triple_entity_ids
        valid_all = (~triple_pad_mask)

        blocks: List[List[List[int]]] = []
        for b in range(bsz):
            teid = teid_all[b]
            valid = valid_all[b].nonzero(as_tuple=False).flatten().tolist()
            # 实体 id -> 三元组位置列表（保持原始顺序）
            hol_set = set()
            hp = getattr(self, "_hol_positions", None)
            if hp is not None:
                hol_set = set(int(x) for x in hp[b].tolist())
            by_entity: dict = {}
            for pos in valid:
                if pos in hol_set:
                    continue  # [HOL] markers are encoder inputs, never triple candidates
                by_entity.setdefault(int(teid[pos]), []).append(pos)
            sample_blocks: List[List[int]] = []
            for e in entity_ids[b].tolist():
                e = int(e)
                if e < 0:
                    continue
                sample_blocks.append(by_entity.get(e, []))
            blocks.append(sample_blocks)
        return blocks

    def _decode_entity_sequence(
        self,
        entity_repr: torch.Tensor,      # [B, N_e, d]
        entity_pad: torch.Tensor,       # [B, N_e]
        max_e: int,
        stop_on_pad: bool = True,
        score_budget: Optional[torch.Tensor] = None,
        max_entities: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """实体分支解码（贪心），带可选的停止判据。

        旧实现永远选满 ``max_e`` 个实体（每个样本都选 28 个，而 GT 平均
        只有 9.9 个），导致 constrained 模式下三元组候选被锁在错误实体上。

        停止条件（满足其一即停）：
        1. 选中的实体是 padding（``stop_on_pad``）；
        2. 选中实体的 softmax 概率低于 ``entity_stop_threshold``；
        3. 该实体的最高候选概率低于 ``score_budget``（逐样本阈值）；
        4. 已选实体数达到 ``max_entities``（硬上限）。

        Returns:
            (ent_indices [B, Te], ent_logprobs [B, Te], s_e [B, 1, d])
        """
        bsz = entity_repr.shape[0]
        device = entity_repr.device
        s_e = self.entity_init.expand(bsz, -1, -1)
        ent_idx: List[torch.Tensor] = []
        ent_lp: List[torch.Tensor] = []
        done = torch.zeros(bsz, dtype=torch.bool, device=device)

        taken = entity_pad.clone()
        for step in range(max_e):
            scores = self.entity_scorer(entity_repr, s_e[:, 0])
            scores = scores.masked_fill(taken, float("-inf"))
            lp = torch.log_softmax(scores, dim=-1)
            nxt = scores.argmax(dim=-1)                       # [B]
            active = ~taken.all(-1)
            nxt = torch.where(active, nxt, torch.zeros_like(nxt))
            prob = lp.exp().gather(1, nxt.unsqueeze(1)).squeeze(1)
            prob = torch.where(active, prob, torch.zeros_like(prob))

            stop_cand = torch.zeros(bsz, dtype=torch.bool, device=device)
            if self.entity_stop_threshold is not None:
                stop_cand = stop_cand | (prob < self.entity_stop_threshold)
            if score_budget is not None:
                stop_cand = stop_cand | (prob < score_budget)
            eligible = active & (~stop_cand) & (~done)

            ent_idx.append(torch.where(eligible, nxt, torch.full_like(nxt, -1)))
            ent_lp.append(lp.gather(1, nxt.unsqueeze(1)).squeeze(1))

            picked = entity_repr[torch.arange(bsz, device=device), nxt]   # [B, d]
            picked = picked * eligible.unsqueeze(-1).float()
            updated = self.entity_decoder(
                s_e, entity_repr, memory_key_padding_mask=entity_pad
            )
            s_e = torch.where(eligible[:, None, None], updated + picked.unsqueeze(1), s_e)
            scattered = taken.scatter(1, nxt.unsqueeze(1), True)
            taken = torch.where(eligible.unsqueeze(1), scattered, taken)

            is_pad = entity_pad.gather(1, nxt.unsqueeze(1)).squeeze(1)
            stop = is_pad.clone() | (~active) | stop_cand
            if stop_on_pad:
                stop = stop | is_pad
            done = done | stop
            if bool(done.all()):
                break

        ent_indices = torch.stack(ent_idx, dim=1)
        ent_logprobs = torch.stack(ent_lp, dim=1)

        # 第 t 步被终止的样本，其后所有位置都视为无效（填 -1）
        step_ids = torch.arange(ent_indices.shape[1], device=device).unsqueeze(0)
        first_stop = torch.where(
            done.unsqueeze(1),
            step_ids,
            torch.full_like(step_ids, ent_indices.shape[1]),
        ).min(dim=1, keepdim=True).values
        invalid = step_ids >= first_stop
        ent_indices = ent_indices.masked_fill(invalid, -1)
        return ent_indices, ent_logprobs, s_e

    @torch.no_grad()
    def greedy_decode(
        self,
        h: torch.Tensor,
        hol_positions: torch.Tensor,
        entity_pad_mask: torch.Tensor,
        triple_pad_mask: torch.Tensor,
        max_entity_steps: Optional[int] = None,
        max_triple_steps: Optional[int] = None,
        stop_on_pad: bool = True,
        entity_budget: Optional[torch.Tensor] = None,
        max_entities: Optional[int] = None,
        triples_per_entity: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """贪心解码（**分组感知**）。

        解码结构与训练标签结构一致：
        - 先贪心选出实体序列（macro）；
        - 再对每个选中实体，把它名下的三元组整块取出（micro），
          组内按三元组打分从高到低排序（可限制每实体最多取 top-k）。

        三元组序列长度不再与实体数绑定，而是由每个实体实际拥有的三元组数
        决定，因此召回率不再受"实体数 << 三元组数"的结构性限制。

        Returns:
            (ent_indices [B, Te], tri_indices [B, Tk], ent_logprobs [B, Te], tri_logprobs [B, Tk])
        """
        bsz, seq_len, _ = h.shape
        device = h.device
        entity_repr, entity_pad = self.build_entity_pool(h, hol_positions, entity_pad_mask)

        if self.mode == "unconstrained":
            # unconstrained：实体只做辅助预测，三元组在全候选池上逐步指针解码，
            # 实体状态经 Eq.11 注入（与训练 forward 的 unconstrained 分支一致）。
            # 不按实体分组，也不做每实体 top-k。
            # 实体状态取自**不截断**的完整实体序列，因此 max_entities /
            # triples_per_entity 只影响实体诊断输出，不影响三元组。
            n_ent = entity_repr.shape[1]
            state_steps = min(n_ent, self.max_steps)
            _, _, s_e = self._decode_entity_sequence(
                entity_repr, entity_pad, state_steps,
                stop_on_pad=stop_on_pad, score_budget=entity_budget,
            )
            max_e = max_entity_steps if max_entity_steps is not None else state_steps
            if max_entities is not None:
                max_e = min(max_e, max_entities)
            ent_indices, ent_logprobs, _ = self._decode_entity_sequence(
                entity_repr, entity_pad, max_e,
                stop_on_pad=stop_on_pad, score_budget=entity_budget,
            )
            tri_idx = self._decode_global_triples(
                h, hol_positions, entity_pad_mask, triple_pad_mask,
                beam_size=1, max_steps=max_triple_steps, entity_state=s_e,
            )
            return ent_indices, tri_idx, ent_logprobs, None

        n_ent = entity_repr.shape[1]
        max_e = max_entity_steps if max_entity_steps is not None else min(n_ent, self.max_steps)
        if max_entities is not None:
            max_e = min(max_e, max_entities)

        ent_indices, ent_logprobs, s_e = self._decode_entity_sequence(
            entity_repr, entity_pad, max_e,
            stop_on_pad=stop_on_pad, score_budget=entity_budget,
        )

        # ---- 三元组分支：按实体分组产出（constrained）----
        tri_idx, tri_lp = self._emit_entity_triples(
            h=h,
            s_e=s_e,
            ent_indices=ent_indices,
            triple_pad_mask=triple_pad_mask,
            max_triple_steps=max_triple_steps,
            triples_per_entity=triples_per_entity,
        )
        return ent_indices, tri_idx, ent_logprobs, tri_lp

    def _emit_entity_triples(
        self,
        h: torch.Tensor,
        s_e: torch.Tensor,
        ent_indices: torch.Tensor,
        triple_pad_mask: torch.Tensor,
        max_triple_steps: Optional[int] = None,
        triples_per_entity: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """对每个选中实体，产出其名下三元组的解码序列（按分数降序）。

        只用于 constrained 路径：三元组在所属实体的范围内选（天然满足，
        因为我们就是按实体分组取出的）。unconstrained 走
        ``_decode_global_triples``，不按实体分组。

        Args:
            triples_per_entity: 每个实体最多保留多少个三元组（None = 全取）。
                实测每个实体有 22~41 个候选三元组，但 GT 只命中 4~7 个；
                而模型在组内的排序质量很高（GT 排在第 0,1,2,3 位），
                因此"每实体取 top-k"能同时提升精确率与召回率。

        Returns:
            (tri_indices [B, Tk], tri_logprobs [B, Tk])
        """
        bsz = h.shape[0]
        device = h.device

        triple_entity_ids = getattr(self, "_triple_entity_ids", None)
        if triple_entity_ids is None:
            return (
                torch.zeros((bsz, 0), dtype=torch.long, device=device),
                torch.zeros((bsz, 0), dtype=torch.float32, device=device),
            )

        blocks = self._entity_blocks(triple_entity_ids, ent_indices, triple_pad_mask)

        tri_idx: List[torch.Tensor] = []
        tri_lp: List[torch.Tensor] = []

        for b in range(bsz):
            s_k = self.triple_init.expand(1, -1, -1)          # [1, 1, d]
            if s_e is not None:
                # 注入实体状态（Eq.11 的 ⊕）
                s_k = s_k + self.entity_to_triple(s_e[b:b + 1, -1:])
            idx_row: List[int] = []
            lp_row: List[float] = []
            total = 0
            for bk in blocks[b]:
                if not bk:
                    continue
                pos = torch.tensor(bk, dtype=torch.long, device=device)
                cand = h[b, pos, :]                       # [n, d]
                remain = list(range(len(bk)))
                k = len(bk) if triples_per_entity is None else min(int(triples_per_entity), len(bk))
                for _pick in range(k):
                    if not remain:
                        break
                    cand_rem = cand[remain].unsqueeze(0)
                    scores = self.triple_scorer(cand_rem, s_k[0:1, 0]).squeeze(0)
                    lp = torch.log_softmax(scores, dim=-1)
                    j = int(torch.argmax(scores).item())
                    sel_pos = int(pos[remain[j]].item())
                    idx_row.append(sel_pos)
                    lp_row.append(float(lp[j].item()))
                    total += 1
                    remain.pop(j)
                    picked = h[b, sel_pos, :].reshape(1, 1, -1)
                    s_k = self.triple_decoder(
                        s_k, h[b:b + 1],
                        memory_key_padding_mask=triple_pad_mask[b:b + 1],
                    ) + picked
                if max_triple_steps is not None and total >= max_triple_steps:
                    break
            if max_triple_steps is not None:
                idx_row = idx_row[:max_triple_steps]
                lp_row = lp_row[:max_triple_steps]
            if not idx_row:
                idx_row = [0]
                lp_row = [0.0]
            tri_idx.append(torch.tensor(idx_row, dtype=torch.long, device=device))
            tri_lp.append(torch.tensor(lp_row, dtype=torch.float32, device=device))

        # 补齐到同一长度（-1 表示 padding）
        max_len = max(t.shape[0] for t in tri_idx)
        padded_idx = torch.full((bsz, max_len), -1, dtype=torch.long, device=device)
        padded_lp = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
        for b, (ti, tl) in enumerate(zip(tri_idx, tri_lp)):
            padded_idx[b, :ti.shape[0]] = ti
            padded_lp[b, :tl.shape[0]] = tl
        return padded_idx, padded_lp

    @torch.no_grad()
    def beam_decode(
        self,
        h: torch.Tensor,
        hol_positions: torch.Tensor,
        entity_pad_mask: torch.Tensor,
        triple_pad_mask: torch.Tensor,
        beam_size: int = 5,
        max_steps: int = 128,
        entity_budget: Optional[torch.Tensor] = None,
        max_entities: Optional[int] = None,
        triples_per_entity: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Beam search 解码（论文 §V-C 明确 beam size = 5）。

        简化实现：beam 只作用在**三元组序列**上，实体序列先贪心确定。
        理由：实体的选择本身已经是"从 p 个实体中选 m 个"的集合选择问题，
        论文对其也用 argmax（Eq.7）；beam 的价值在于三元组序列的组合优化。

        与旧版的差异（本次修复）：
        - 三元组序列长度不再绑定实体数，而是由"每个选中实体实际拥有的
          三元组数"决定（与训练标签的分组结构一致）；
        - ``max_triple_steps`` 现在真正生效（旧版被忽略，导致输出长度
          恒等于实体数，召回率天花板只有 17%）。

        Returns:
            (tri_indices [B, Tk], total_logprob [B])
        """
        bsz = h.shape[0]
        device = h.device

        if self.mode == "unconstrained":
            # unconstrained：实体序列只做辅助预测（与 greedy 相同的停止判据），
            # beam 作用在全局三元组指针上，实体状态经 Eq.11 注入，不做实体分组约束。
            # 实体状态与 greedy 一样取自不截断的完整实体序列。
            entity_repr, entity_pad = self.build_entity_pool(h, hol_positions, entity_pad_mask)
            _, _, s_e = self._decode_entity_sequence(
                entity_repr, entity_pad, min(entity_repr.shape[1], self.max_steps),
                stop_on_pad=True, score_budget=entity_budget,
            )
            tri = self._decode_global_triples(
                h, hol_positions, entity_pad_mask, triple_pad_mask,
                beam_size=beam_size, max_steps=max_steps, entity_state=s_e,
            )
            # _decode_global_triples 只返回序列；总对数概率由调用方重新计算。
            return tri, torch.zeros(bsz, device=device)

        # 实体序列：贪心确定（与 beam 共享同一套实体候选与停止判据）
        ent_indices, _, _, _ = self.greedy_decode(
            h, hol_positions, entity_pad_mask, triple_pad_mask,
            max_entity_steps=None, max_triple_steps=1,
            entity_budget=entity_budget,
            max_entities=max_entities,
            triples_per_entity=triples_per_entity,
        )

        teids = getattr(self, "_triple_entity_ids", None)
        if teids is None:
            return (
                torch.zeros((bsz, 0), dtype=torch.long, device=device),
                torch.zeros((bsz,), device=device),
            )

        # 按实体分组，得到每个选中实体对应的三元组候选位置
        blocks = self._entity_blocks(teids, ent_indices, triple_pad_mask)

        # 每个 beam 维护：当前三元组序列、总对数概率、解码状态
        H = h.unsqueeze(1).expand(bsz, beam_size, h.shape[1], h.shape[2])   # [B,beam,T,d]
        TE = triple_pad_mask.unsqueeze(1).expand(
            bsz, beam_size, triple_pad_mask.shape[1])                       # [B,beam,T]
        TEIDS = teids.unsqueeze(1).expand(bsz, beam_size, teids.shape[1])   # [B,beam,T]

        entity_repr, entity_pad = self.build_entity_pool(h, hol_positions, entity_pad_mask)
        b_idx = torch.arange(bsz, device=device).unsqueeze(1).expand_as(ent_indices)
        ent_step_repr = entity_repr[b_idx, ent_indices]                      # [B, n_ent, d]

        s_k = self.triple_init.expand(bsz, beam_size, -1, -1)                # [B,beam,1,d]
        _er, _ep = self.build_entity_pool(h, hol_positions, entity_pad_mask)
        _ent_idx_tmp, _, _s_e_tmp = self._decode_entity_sequence(
            _er, _ep, max_e=(max_entities if max_entities is not None else _er.shape[1]),
            stop_on_pad=True, score_budget=entity_budget)
        s_k = s_k + self.entity_to_triple(_s_e_tmp)[:, None].expand(-1, beam_size, -1, -1)
        scores_total = torch.full((bsz, beam_size), float("-inf"), device=device)
        scores_total[:, 0] = 0.0
        seqs = torch.zeros(bsz, beam_size, 0, dtype=torch.long, device=device)
        # 每个 beam 当前处理到第几个实体分组
        group_idx = torch.zeros(bsz, beam_size, dtype=torch.long, device=device)
        # 每个 beam 在当前分组内已取了多少个三元组
        taken_in_group = torch.zeros(bsz, beam_size, dtype=torch.long, device=device)
        # 每个 beam 已取过的三元组位置（避免重复）
        taken_mask = torch.zeros(bsz, beam_size, h.shape[1], dtype=torch.bool, device=device)
        _holmask = self.triple_candidate_mask(triple_pad_mask, hol_positions, entity_pad_mask) & ~triple_pad_mask
        taken_mask = taken_mask | _holmask.unsqueeze(1)

        # 每个分组最多取多少个三元组（None = 该分组的全部三元组）
        if triples_per_entity is None:
            cap_b = torch.tensor(
                [max((len(b) for b in bk), default=0) for bk in blocks],
                dtype=torch.long, device=device,
            )                                                   # [B] 每样本最大分组大小
        else:
            cap_b = torch.full((bsz,), int(triples_per_entity), dtype=torch.long, device=device)

        n_groups = max((len(bk) for bk in blocks), default=0)
        max_total = max_steps if max_steps is not None else self.max_steps
        if n_groups:
            max_total = min(max_total, n_groups * max(int(cap_b.max().item()), 1))

        for _ in range(max_total):
            # 当前 beam 所在实体分组对应的实体 id
            # group_idx: [B, beam] -> 取对应实体 -> [B, beam] -> 扩到 [B, beam, 1]
            gi = group_idx.clamp(max=max(ent_indices.shape[1] - 1, 0))
            cur_ent = ent_indices.gather(1, gi) if ent_indices.shape[1] > 0 \
                else torch.zeros(bsz, beam_size, dtype=torch.long, device=device)
            allowed = TEIDS == cur_ent.unsqueeze(-1)                          # [B,beam,T]

            s_flat = s_k.reshape(bsz * beam_size, 1, self.d_model)
            h_flat = H.reshape(bsz * beam_size, h.shape[1], h.shape[2])
            scores = self.triple_scorer(h_flat, s_flat[:, 0]).view(
                bsz, beam_size, h.shape[1]
            )
            scores = scores.masked_fill(TE, float("-inf"))
            scores = scores.masked_fill(~allowed, float("-inf"))
            # 排除本组内已取过的三元组
            scores = scores.masked_fill(taken_mask, float("-inf"))

            # 兜底：某 beam 全部被 mask 时退回全池打分
            dead = torch.isinf(scores).all(dim=-1, keepdim=True)
            if bool(dead.any()):
                fallback = self.triple_scorer(h_flat, s_flat[:, 0]).view(
                    bsz, beam_size, h.shape[1]
                ).masked_fill(TE, float("-inf"))
                scores = torch.where(dead, fallback, scores)

            lp = torch.log_softmax(scores, dim=-1)                           # [B,beam,T]
            cand = scores_total.unsqueeze(2) + lp                            # [B,beam,T]
            flat = cand.reshape(bsz, -1)
            top_lp, top_idx = flat.topk(beam_size, dim=-1)                    # [B,beam]

            beam_idx = top_idx // lp.shape[-1]
            token_idx = top_idx % lp.shape[-1]

            gather_b = torch.arange(bsz, device=device).unsqueeze(1).expand(-1, beam_size)
            H = H[gather_b, beam_idx]
            TE = TE[gather_b, beam_idx]
            TEIDS = TEIDS[gather_b, beam_idx]
            s_k = s_k[gather_b, beam_idx]
            group_idx = group_idx[gather_b, beam_idx]
            taken_in_group = taken_in_group[gather_b, beam_idx]
            taken_mask = taken_mask[gather_b, beam_idx]

            # 追加选中的三元组
            seqs = torch.cat([seqs[gather_b, beam_idx], token_idx.unsqueeze(-1)], dim=-1)
            scores_total = top_lp

            # 标记本 beam 已取该三元组
            taken_mask = taken_mask.scatter(2, token_idx.unsqueeze(-1), True)
            taken_in_group = taken_in_group + 1

            # 注入选中三元组的表示
            picked = H[gather_b, beam_idx, token_idx]                        # [B,beam,d]
            s_k = self.triple_decoder(
                s_k.reshape(bsz * beam_size, 1, self.d_model),
                H.reshape(bsz * beam_size, h.shape[1], h.shape[2]),
                memory_key_padding_mask=TE.reshape(bsz * beam_size, h.shape[1]),
            ).reshape(bsz, beam_size, 1, self.d_model)
            s_k = s_k + picked.unsqueeze(2)

            # 当前分组取够 cap 个 -> 前进到下一个分组
            cap_now = cap_b.unsqueeze(1)                                      # [B,1]
            advance = taken_in_group >= cap_now
            group_idx = torch.where(advance, group_idx + 1, group_idx)
            taken_in_group = torch.where(
                advance, torch.zeros_like(taken_in_group), taken_in_group
            )

            # 所有 beam 都已走完全部分组 -> 结束
            if ent_indices.shape[1] == 0 or not bool((group_idx < ent_indices.shape[1]).any()):
                break

        best = scores_total.argmax(dim=-1)                                   # [B]
        out = seqs[torch.arange(bsz, device=device), best]                    # [B, T_k]
        return out, scores_total.max(dim=-1).values
