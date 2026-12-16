"""Entity-Centric Local-Global Encoder 与 Attention Fusion (§IV-B)。

论文 §IV-B 的三个组件：

**(a) Local Intra-Entity Encoder**
    块对角 self-attention mask。同一个实体内部的三元组互相可见，
    跨实体不可见 → 得到实体内部（细粒度）表示 L。

**(b) Global Inter-Entity Encoder**
    全 0 mask，所有三元组互相可见 → 得到跨实体（全局）表示 G。

**(c) Attention Fusion Module (Eq.4)**

        H = σ(L ⊕ G) ⊗ L + (1 − σ(L ⊕ G)) ⊗ G

    σ 是 Sigmoid，⊕ 是逐元素加，⊗ 是逐元素乘。即用一个 Sigmoid 门控
    对"局部"与"全局"两个视角做软选择 / 加权平均。

    论文说该模块"can be executed multiple times by iteratively using the
    output of the fusion process as the initial structured input
    representations"，但没有写清下一次融合的 L/G 从哪来。这里实现两种模式：

    - ``parallel``（默认）：L、G 各算一次，N 次融合用 **N 个独立的融合头**，
      第 i 个头在 (L, G) 上独立做门控，其输出按顺序串联后作为最终 H。
      这对应"多次软选择不同特征子空间"的解读。
    - ``cascade``：第 i 层把上一层的输出再与 G 融合，即
      H_1 = fuse(L, G)，H_2 = fuse(H_1, G)。对应"用融合输出作为初始输入
      表示，迭代精化"的字面解读。

    消融（Table V）显示 1 层融合已足够（54.07），2 层几乎无增益（54.49）。
"""

from __future__ import annotations

import math
from typing import Optional

import copy

import torch
import torch.nn as nn


def build_local_mask(entity_ids: torch.Tensor, pad_mask: Optional[torch.Tensor] = None,
                     n_heads: int = 1) -> torch.Tensor:
    """构造块对角 self-attention mask (§IV-B-a, Eq.3)。

    Args:
        entity_ids: [B, T] 每个位置所属实体 id。
        pad_mask:  [B, T] True 表示 padding 位置。
        n_heads:   注意力头数。PyTorch 要求 3D attn_mask 形状为
                   ``(B * n_heads, T, T)``，因此 batch 维需按头数重复。

    Returns:
        [B * n_heads, T, T] 的 bool mask：True = 不可关注，False = 可关注。

    规则：位置 i 可以关注位置 j 当且仅当
        (i, j 都不是 padding) 且 (entity_ids[i] == entity_ids[j])

    **只屏蔽 padding 列（键方向），不屏蔽 padding 行（query 方向）**：
    query 行全为 -inf 会让 softmax 产生 NaN。因此 padding query 允许
    关注任意有效 key；其最终输出由 encoder/hunter 显式清零。
    """
    bsz, seq_len = entity_ids.shape
    same_entity = entity_ids.unsqueeze(2) == entity_ids.unsqueeze(1)   # [B, T, T]

    # 组合成 "valid" 布尔矩阵
    valid = same_entity
    if pad_mask is not None:
        # Padding queries may attend valid keys to avoid all-masked rows.
        valid = (valid | pad_mask.unsqueeze(2)) & (~pad_mask).unsqueeze(1)

    # bool mask：True = 不可关注
    mask = ~valid
    return _expand_heads(mask, n_heads)


def _expand_heads(mask: torch.Tensor, n_heads: int) -> torch.Tensor:
    """把 [B, T, T] 的 mask 展开为 PyTorch 需要的 [B * n_heads, T, T]。"""
    if n_heads <= 1:
        return mask
    bsz, t, s = mask.shape
    return mask.unsqueeze(1).expand(bsz, n_heads, t, s).reshape(bsz * n_heads, t, s)


def build_global_mask(pad_mask: Optional[torch.Tensor], seq_len: int,
                      device: torch.device, n_heads: int = 1) -> torch.Tensor:
    """构造全局 mask (§IV-B-b)：全 0，仅屏蔽 padding 列。

    **只屏蔽列，不屏蔽行**。原因：PyTorch 的 attention 在 query 行全为
    -inf 时，softmax 仍会产生 NaN；而把 padding 行也置 -inf 反而会让
    情况更糟（实测 NaN 数量激增）。

    padding 行（作为 query）的 NaN 问题由调用方通过
    ``key_padding_mask`` 解决——PyTorch 的 ``TransformerEncoder`` 在
    使用 ``key_padding_mask`` 时会自动把 padding 行的输出置零，
    且不会产生 NaN。

    因此本函数只负责"哪些键可以被关注"（列方向），
    而"哪些 query 无效"（行方向）交给 ``key_padding_mask``。

    Returns:
        [B * n_heads, T, T] 的 bool mask：True = 不可关注。
    """
    if pad_mask is None:
        base = torch.zeros(1, seq_len, seq_len, dtype=torch.bool, device=device)
        return _expand_heads(base, n_heads)
    bsz = pad_mask.shape[0]
    # True = 不可关注；只屏蔽列（键方向），行方向交给 key_padding_mask
    mask = pad_mask.unsqueeze(1).expand(bsz, seq_len, seq_len).clone()
    return _expand_heads(mask, n_heads)


class AttentionFusion(nn.Module):
    """Attention Fusion Module (§IV-B-c, Eq.4)。

        H = σ(L ⊕ G) ⊗ L + (1 − σ(L ⊕ G)) ⊗ G
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model

    def forward(self, local: torch.Tensor, global_: torch.Tensor) -> torch.Tensor:
        """local/global_: [B, T, d_model] -> [B, T, d_model]"""
        gate = torch.sigmoid(local + global_)          # σ(L ⊕ G)
        return gate * local + (1.0 - gate) * global_


class LocalGlobalEncoder(nn.Module):
    """Entity-Centric Local-Global Encoder (§IV-B)。

    结构：
        H0  --local encoder (block-diag mask)-->  L
        H0  --global encoder (all-zero mask)  -->  G
        H   = fusion(L, G)  (×N)

    消融开关：
        - ``entity_aware=False``：local encoder 退化为全 0 mask，即退化成
          **Plain Transformer Encoder**（Table V 第 1 行）。
        - ``n_fusion=0``：plain 只运行 global；entity-aware 同时运行 local/global，输出直接相加 L + G。
        - ``n_fusion=1/2``：对应 Table V 后两行。
    """

    def __init__(
        self,
        d_model: int = 300,
        n_layers: int = 2,
        n_heads: int = 2,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.2,
        n_fusion: int = 1,
        entity_aware: bool = True,
        fusion_mode: str = "parallel",
    ) -> None:
        super().__init__()
        if fusion_mode not in ("parallel", "cascade"):
            raise ValueError(f"fusion_mode 必须是 parallel 或 cascade，收到 {fusion_mode}")

        self.d_model = d_model
        self.n_fusion = n_fusion
        self.entity_aware = entity_aware
        self.fusion_mode = fusion_mode
        self.n_heads = n_heads

        ff_dim = dim_feedforward if dim_feedforward is not None else 4 * d_model

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,
            norm_first=False,
        )
        self.local_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        # deepcopy: the paper's local/global encoders are separate modules.
        # Sharing one ``encoder_layer`` template (the old code) silently tied
        # their weights, halving encoder capacity.
        self.global_encoder = nn.TransformerEncoder(
            copy.deepcopy(encoder_layer), num_layers=n_layers)

        if fusion_mode == "parallel":
            # N 个独立融合头，各自对 (L, G) 做门控
            self.fusions = nn.ModuleList([AttentionFusion(d_model) for _ in range(n_fusion)])
        else:
            self.fusions = nn.ModuleList([AttentionFusion(d_model) for _ in range(n_fusion)])

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h0: torch.Tensor,                  # [B, T, d_model]
        entity_ids: torch.Tensor,          # [B, T]
        pad_mask: Optional[torch.Tensor] = None,   # [B, T] True=padding
    ) -> torch.Tensor:
        """返回融合后的表示 H：[B, T, d_model]。

        Note:
            PyTorch 的 ``TransformerEncoder`` 对 2D mask 视为 (src, tgt)，
            对 3D mask 视为 (batch, src, tgt)，与论文 Eq.3 的定义一致。
        """
        bsz, seq_len, _ = h0.shape
        device = h0.device

        # PyTorch 的 key_padding_mask 会自动把 padding 位置的输出置零，
        # 且不会出现"query 行全 -inf 导致 softmax NaN"的问题。
        # 这与 3D attn_mask 互补：3D mask 负责块对角结构（local 分支），
        # key_padding_mask 负责 padding 的行列屏蔽。
        key_padding_mask = pad_mask

        if self.entity_aware:
            local_mask = build_local_mask(entity_ids, pad_mask, n_heads=self.n_heads)
        else:
            # 退化：local 也用全 0 mask（等价于 plain transformer 的第二个分支）
            local_mask = build_global_mask(pad_mask, seq_len, device, n_heads=self.n_heads)

        global_mask = build_global_mask(pad_mask, seq_len, device, n_heads=self.n_heads)

        if self.n_fusion == 0:
            global_ = self.global_encoder(
                h0, mask=global_mask, src_key_padding_mask=key_padding_mask)
            if self.entity_aware:
                # A2 ADDS local entity encoding to global encoding; it does not
                # replace the global branch. Direct addition is the user-defined
                # no-LG baseline: no scaling, sigmoid gate or new parameters.
                local = self.local_encoder(
                    h0, mask=local_mask, src_key_padding_mask=key_padding_mask)
                h = local + global_
            else:
                h = global_
            if pad_mask is not None:
                h = h.masked_fill(pad_mask.unsqueeze(-1), 0.0)
            return self.dropout(h)

        local = self.local_encoder(h0, mask=local_mask, src_key_padding_mask=key_padding_mask)
        global_ = self.global_encoder(h0, mask=global_mask, src_key_padding_mask=key_padding_mask)

        if self.fusion_mode == "cascade":
            # 级联：第 i 层把上一层的输出再与 G 融合 (H_i = fuse(H_{i-1}, G))
            h = local
            for i in range(self.n_fusion):
                h = self.fusions[i](h, global_)
            return self.dropout(h)

        # parallel：每层都在原始 (L, G) 上独立门控，输出取平均
        fused = [self.fusions[i](local, global_) for i in range(self.n_fusion)]
        h = torch.stack(fused, dim=0).mean(dim=0)
        return self.dropout(h)


class PositionalEncoding(nn.Module):
    """标准正弦位置编码（论文未明确提及，但 Transformer 编码器需要位置信息）。"""

    def __init__(self, d_model: int, max_len: int = 2048) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))   # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, d_model]"""
        return x + self.pe[:, : x.size(1), :]
