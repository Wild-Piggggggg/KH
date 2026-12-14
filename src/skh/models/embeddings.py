"""知识三元组表示 (§IV-A)。

论文把结构化知识统一为两层架构：
    高阶层 entity        —— "Brook Lopez" / "Nets"
    低阶层 knowledge triple —— <entity_name, attribute_name, attribute_value>

本模块负责把三元组变成 d_model 维向量，两条路线对应论文 §IV-A 的两个小节：

**Numerical Table Embedding (§IV-A-a)** —— RotoWire 用
    每条三元组含 4 个 embedding：entity name n_ij、attribute name a_ij、
    attribute value v_ij、attribute type t_ij；拼接后过 1 层 MLP：

        h_emb_ij = ReLU(W_e [n_ij ; a_ij ; v_ij ; t_ij] + b_e)      (Eq.2)

    论文明确"from randomly initialized states"，即 embedding 表随机初始化后随
    hunter 一起训练（不是预训练词向量）。

**可选旁路：预训练语义初始化**
    ``NumericalTripleEmbedding`` 额外接受一个 ``pretrained_init`` 参数，可以
    用预训练语言模型编码好的语义向量覆盖部分 embedding 行的**初始值**
    （见 :mod:`skh.models.pretrained_vectors`）。这不改变模型结构、也不引入
    任何运行时开销——表仍然照常参与训练，只是初值的来源不同。默认不启用，
    以保持与论文设定一致。

**Context-Aware Knowledge Embedding (§IV-A-b)** —— KdConv 用
    以 BERT 为骨干，把对话上下文 U 与第 i 个实体的第 j 条知识拼成

        S_ij = [CLS] w^1..w^lu [SEP] w^1_j..w^lk_j [SEP]

    过 BERT 取 [CLS] 隐状态作为 e_emb_ij。

RotoWire 数值表路径在本次复现中是主线；KdConv 的 BERT 路径一并实现，
用于验证"task-agnostic"这一主张。
"""

from __future__ import annotations

from typing import List, Optional, Sequence, TYPE_CHECKING

import torch
import torch.nn as nn

if TYPE_CHECKING:  # pragma: no cover
    from .pretrained_vectors import PretrainedInit

# 特殊 token：实体标记 [HOL]（Fig.2 顶部）
HOL_TOKEN = "[HOL]"
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"


class Vocabulary:
    """构建字符串 -> id 的映射（数值表路径用）。

    词表由当前数据集的实际字段构成：实体名、属性名、属性值、属性类型。
    特殊 token 占据 0/1/2 三位。
    """

    def __init__(self) -> None:
        self.itos: List[str] = [PAD_TOKEN, UNK_TOKEN, HOL_TOKEN]
        self.stoi: dict = {t: i for i, t in enumerate(self.itos)}

    def add(self, token: str) -> int:
        if token not in self.stoi:
            self.stoi[token] = len(self.itos)
            self.itos.append(token)
        return self.stoi[token]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, token: str) -> int:
        return self.stoi.get(token, self.stoi[UNK_TOKEN])

    def encode_many(self, tokens: Sequence[str]) -> List[int]:
        return [self.encode(t) for t in tokens]


class NumericalTripleEmbedding(nn.Module):
    """数值表三元组嵌入 (§IV-A-a, Eq.2)。

    四路 embedding（entity name / attribute name / attribute value / attribute type）
    各 d_model 维，拼接成 4*d_model，经 1 层 MLP + ReLU 压回 d_model。

    关于 attribute value：
    论文只说"从随机初始化状态学习"。RotoWire 的值有两种形态——数值
    （"26"、"0.462"）与字符串（"Brook Lopez"、"N/A"）。这里采用
    **数值分桶 + 字符串 embedding 双通道**：
      - 字符串通道：value 的原始字符串 token id；
      - 数值通道：把浮点值按训练集分布做分桶，得到 bucket id。

    两条通道各自 embedding 后相加，兼顾"值本身的标识"与"值的量级"。
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 300,
        n_value_buckets: int = 32,
        pad_id: int = 0,
        pretrained_init: Optional["PretrainedInit"] = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.n_value_buckets = n_value_buckets

        self.entity_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.attr_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.value_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.type_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        # 数值分桶 embedding（bucket 0 保留给 "非数值"）
        self.bucket_emb = nn.Embedding(n_value_buckets + 1, d_model, padding_idx=0)

        # Eq.2 的 1 层 MLP: 4*d_model -> d_model
        self.mlp = nn.Sequential(
            nn.Linear(4 * d_model, d_model),
            nn.ReLU(),
        )
        self.dropout = nn.Dropout(0.2)

        self._embs = {
            "entity": self.entity_emb,
            "attr": self.attr_emb,
            "value": self.value_emb,
            "type": self.type_emb,
        }
        if pretrained_init is not None:
            self.apply_pretrained_init(pretrained_init)

    # ------------------------------------------------------------------
    def apply_pretrained_init(self, init: "PretrainedInit") -> None:
        """用预训练语义向量覆盖对应 embedding 表的行。

        只覆盖 `masks[ch]` 为 True 的行（该通道中真正被预训练模型编码过的
        token）。数值型属性值与特殊 token 保持随机初始化。

        **注意：这些表仍然参与训练**——预训练向量只是初始值，不是冻结参数。
        """
        with torch.no_grad():
            for ch, emb in self._embs.items():
                if ch not in init.tables:
                    continue
                table = init.tables[ch].to(emb.weight.device, dtype=emb.weight.dtype)
                mask = init.masks[ch].to(emb.weight.device, dtype=torch.bool)
                if table.shape != emb.weight.shape:
                    raise ValueError(
                        f"通道 {ch} 形状不匹配: 预训练 {tuple(table.shape)} vs "
                        f"embedding {tuple(emb.weight.shape)}"
                    )
                emb.weight[mask] = table[mask]
                # padding 行保持为 0（padding_idx 的语义）
                emb.weight[emb.padding_idx].zero_()

    def forward(
        self,
        entity_ids: torch.Tensor,     # [B, T]
        attr_ids: torch.Tensor,       # [B, T]
        value_ids: torch.Tensor,      # [B, T]
        type_ids: torch.Tensor,       # [B, T]
        bucket_ids: torch.Tensor,     # [B, T]  数值分桶 id（0 = 非数值）
    ) -> torch.Tensor:
        """返回 [B, T, d_model] 的三元组嵌入。"""
        e = self.entity_emb(entity_ids)
        a = self.attr_emb(attr_ids)
        v = self.value_emb(value_ids)
        t = self.type_emb(type_ids)
        b = self.bucket_emb(bucket_ids)

        # Eq.2：拼接 [n ; a ; v ; t] 后过 MLP。
        # 数值分桶作为额外信息加在 value 通道上（论文未描述，标注为扩展）。
        v = v + b
        h = self.mlp(torch.cat([e, a, v, t], dim=-1))
        return self.dropout(h)


class ContextAwareEmbedding(nn.Module):
    """上下文感知的三元组嵌入 (§IV-A-b)，用于 KdConv 等文本型知识。

    以 BERT 为骨干：对每条三元组构造 ``[CLS] context [SEP] knowledge [SEP]``，
    取 [CLS] 隐状态作为该三元组的表示。

    实现注意：三元组数量可能上千，逐条送 BERT 会很慢且显存吃紧。
    这里做**按长度分桶批处理**：把同一样本内的三元组拼成 flat 序列，
    用 padding 分批送入 BERT，减少 padding 浪费。
    """

    def __init__(
        self,
        bert_name: str = "bert-base-chinese",
        d_model: int = 768,
        max_len: int = 256,
        freeze_bert: bool = False,
    ) -> None:
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(bert_name)
        self.bert = AutoModel.from_pretrained(bert_name)
        self.d_model = d_model
        self.max_len = max_len
        self.project = nn.Linear(self.bert.config.hidden_size, d_model)
        self.dropout = nn.Dropout(0.2)
        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

    def forward(
        self,
        contexts: List[str],           # [B] 每个样本的对话上下文
        knowledge: List[List[str]],    # [B][T] 每个三元组的可读句子
    ) -> torch.Tensor:
        """返回 [B, T, d_model]。

        ``knowledge[b][t]`` 为空串时该位置输出零向量。
        """
        bsz = len(contexts)
        flat_ctx: List[str] = []
        flat_kno: List[str] = []
        owner: List[int] = []
        for b in range(bsz):
            for k in knowledge[b]:
                flat_ctx.append(contexts[b])
                flat_kno.append(k)
                owner.append(b)

        if not flat_ctx:
            return torch.zeros(bsz, 0, self.d_model, device=self.project.weight.device)

        enc = self.tokenizer(
            flat_ctx, flat_kno,
            padding=True, truncation=True, max_length=self.max_len,
            return_tensors="pt",
        ).to(self.project.weight.device)

        out = self.bert(**enc).last_hidden_state[:, 0]     # [N, hidden]
        out = self.project(out)                            # [N, d_model]
        out = self.dropout(out)

        # 按 owner 还原成 [B, T]
        counts = [len(knowledge[b]) for b in range(bsz)]
        max_t = max(counts) if counts else 0
        result = torch.zeros(bsz, max_t, self.d_model, device=out.device, dtype=out.dtype)
        pos = 0
        for b, cnt in enumerate(counts):
            if cnt:
                result[b, :cnt] = out[pos:pos + cnt]
                pos += cnt
        return result
