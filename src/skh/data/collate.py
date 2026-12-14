"""批次构造 (collate)。

把 :class:`skh.data.schema.Sample` 列表转成模型需要的张量。

序列布局（§IV-A 的 [HOL] 标记，Fig.2 顶部）::

    [HOL] e1_triple_1  [HOL] e1_triple_2  ...  [HOL] e2_triple_1  ...

即每个实体的三元组**连续存放**，且实体边界由 [HOL] 标记分隔。
``[HOL]`` 本身也是一个占位位置，参与 self-attention，并充当 Entity Selector
的候选池来源。

每个 batch 需要产出：
    - ``entity_ids``   [B, T]      每个位置所属实体 id（[HOL] 位置属于该实体）
    - ``hol_positions`` [B, N_e]   每个实体 [HOL] 的位置下标
    - ``triple_entity_ids`` [B, T] 每个位置三元组所属实体 id
    - padding masks、嵌入四路 id、GT 序列等
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

from .schema import Sample


@dataclass
class Batch:
    """一个 batch 的全部张量。"""

    # ---- 嵌入输入 ----
    entity_ids: torch.Tensor        # [B, T]   实体名字符串 id
    attr_ids: torch.Tensor          # [B, T]   属性名字符串 id
    value_ids: torch.Tensor         # [B, T]   属性值字符串 id
    type_ids: torch.Tensor          # [B, T]   属性类型字符串 id
    bucket_ids: torch.Tensor        # [B, T]   数值分桶 id（0=非数值）

    # ---- 结构 ----
    struct_entity_ids: torch.Tensor     # [B, T]    结构用：位置所属实体 id
    hol_positions: torch.Tensor         # [B, N_e]  [HOL] 位置
    triple_entity_ids: torch.Tensor     # [B, T]    三元组所属实体 id
    triple_pad_mask: torch.Tensor       # [B, T]    True=padding
    entity_pad_mask: torch.Tensor       # [B, N_e]  True=padding

    # ---- 标签 ----
    gt_entities: torch.Tensor           # [B, T_e]  -1 = padding
    gt_triples: torch.Tensor            # [B, T_k]  -1 = padding
    gt_triple_owner: torch.Tensor       # [B, T_k]  每个 GT 三元组所属实体 id
    num_entities: torch.Tensor          # [B]       实体总数 p

    # ---- 元信息 ----
    sample_ids: List[int]
    targets: List[str]

    def to(self, device: torch.device) -> "Batch":
        for k, v in list(self.__dict__.items()):
            if isinstance(v, torch.Tensor):
                setattr(self, k, v.to(device))
        return self


def build_vocab(samples: Sequence[Sample]) -> "object":
    """从数据集构建词表（数值表路径）。

    词表条目：实体名、属性名、属性值、属性类型。所有字段统一进一个词表，
    因为它们都是"字符串 token"，共享 embedding 表不影响正确性
    （Eq.2 的 MLP 已经在拼接后区分了四个通道的角色）。
    """
    from ..models.embeddings import Vocabulary

    vocab = Vocabulary()
    for s in samples:
        for t in s.triples:
            vocab.add(t.entity_name)
            vocab.add(t.attr_name)
            vocab.add(t.attr_value)
            vocab.add(t.attr_type or "NONE")
    return vocab


def compute_value_buckets(
    samples: Sequence[Sample], n_buckets: int = 32
) -> Dict[str, float]:
    """计算数值分桶的边界。

    做法：收集所有数值型属性值，归一化到 [0, 1]（用 min-max），
    再均分成 ``n_buckets`` 个桶。返回 (min, max) 供推理时复用。
    """
    vals: List[float] = []
    for s in samples:
        for t in s.triples:
            if t.is_numeric:
                try:
                    vals.append(float(t.attr_value))
                except ValueError:
                    pass
    if not vals:
        return {"min": 0.0, "max": 1.0}
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        hi = lo + 1.0
    return {"min": lo, "max": hi}


def bucketize(value: str, is_numeric: bool, bounds: Dict[str, float],
              n_buckets: int = 32) -> int:
    """把数值映射到桶 id（1..n_buckets，0 表示非数值）。"""
    if not is_numeric:
        return 0
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0
    lo, hi = bounds["min"], bounds["max"]
    norm = (v - lo) / (hi - lo)
    norm = min(max(norm, 0.0), 1.0)
    idx = int(norm * n_buckets) + 1
    return min(idx, n_buckets)


def collate(
    samples: List[Sample],
    vocab,
    bucket_bounds: Optional[Dict[str, float]] = None,
    n_buckets: int = 32,
    max_triples: Optional[int] = None,
    max_entities: Optional[int] = None,
    max_gt_triples: Optional[int] = None,
    max_gt_entities: Optional[int] = None,
) -> Batch:
    """把样本列表打包成 batch。

    Args:
        samples: 样本列表。
        vocab: :class:`Vocabulary`（或任何有 ``encode`` 方法的对象）。
        bucket_bounds: 数值分桶边界。
        n_buckets: 桶数量。
        max_triples: 截断三元组数（每样本）。
        max_entities: 截断实体数。
        max_gt_triples: 截断 GT 三元组序列长度。
        max_gt_entities: 截断 GT 实体序列长度。
    """
    bsz = len(samples)
    bounds = bucket_bounds or {"min": 0.0, "max": 1.0}

    # ---- 1. 逐样本展开成"位置序列" ----
    # 每个位置要么是一个 [HOL] 标记，要么是一个三元组。
    # entity_ids_seq: 每个位置对应的"实体名" token id
    # attr/value/type: 仅三元组位置有意义，HOL 位置用占位 id
    seq_ent: List[List[int]] = []
    seq_attr: List[List[int]] = []
    seq_val: List[List[int]] = []
    seq_type: List[List[int]] = []
    seq_bucket: List[List[int]] = []
    seq_struct_entity: List[List[int]] = []
    seq_triple_entity: List[List[int]] = []
    hol_pos: List[List[int]] = []

    for s in samples:
        e_ids, a_ids, v_ids, t_ids, b_ids = [], [], [], [], []
        struct_ids, tri_ids, hps = [], [], []

        # 每个实体的三元组区间
        for e_id, (start, end) in enumerate(s.entity_spans):
            # [HOL] 标记位置
            hps.append(len(e_ids))
            e_ids.append(vocab.encode(s.entities[e_id]))
            a_ids.append(vocab.encode("[HOL]"))
            v_ids.append(vocab.encode("[HOL]"))
            t_ids.append(vocab.encode("[HOL]"))
            b_ids.append(0)
            struct_ids.append(e_id)
            tri_ids.append(e_id)

            for ti in range(start, end):
                t = s.triples[ti]
                e_ids.append(vocab.encode(t.entity_name))
                a_ids.append(vocab.encode(t.attr_name))
                v_ids.append(vocab.encode(t.attr_value))
                t_ids.append(vocab.encode(t.attr_type or "NONE"))
                b_ids.append(bucketize(t.attr_value, t.is_numeric, bounds, n_buckets))
                struct_ids.append(e_id)
                tri_ids.append(e_id)

        seq_ent.append(e_ids)
        seq_attr.append(a_ids)
        seq_val.append(v_ids)
        seq_type.append(t_ids)
        seq_bucket.append(b_ids)
        seq_struct_entity.append(struct_ids)
        seq_triple_entity.append(tri_ids)
        hol_pos.append(hps)

    # ---- 2. 截断 ----
    if max_triples is not None:
        for i in range(bsz):
            # 保证截断后仍保留尽量多的 [HOL]：先按位置截断，再修正 hol_pos
            seq_ent[i] = seq_ent[i][:max_triples]
            seq_attr[i] = seq_attr[i][:max_triples]
            seq_val[i] = seq_val[i][:max_triples]
            seq_type[i] = seq_type[i][:max_triples]
            seq_bucket[i] = seq_bucket[i][:max_triples]
            seq_struct_entity[i] = seq_struct_entity[i][:max_triples]
            seq_triple_entity[i] = seq_triple_entity[i][:max_triples]
            hol_pos[i] = [p for p in hol_pos[i] if p < max_triples]
    if max_entities is not None:
        for i in range(bsz):
            hol_pos[i] = hol_pos[i][:max_entities]
            # 保留的实体所对应的三元组也要被截断
            if hol_pos[i]:
                limit = hol_pos[i][-1] + 1
                # 找到最后一个保留实体之后的全部三元组位置
                keep = set(hol_pos[i])
                # 重新计算：位置所属实体在保留集合内则保留
                new_mask = [e in keep for e in seq_struct_entity[i]]
                last_keep = max([j for j, k in enumerate(new_mask) if k], default=-1)
                cut = last_keep + 1
                seq_ent[i] = seq_ent[i][:cut]
                seq_attr[i] = seq_attr[i][:cut]
                seq_val[i] = seq_val[i][:cut]
                seq_type[i] = seq_type[i][:cut]
                seq_bucket[i] = seq_bucket[i][:cut]
                seq_struct_entity[i] = seq_struct_entity[i][:cut]
                seq_triple_entity[i] = seq_triple_entity[i][:cut]

    # ---- 3. 对齐到 batch ----
    max_t = max((len(x) for x in seq_ent), default=0)
    max_e = max((len(x) for x in hol_pos), default=0)

    pad_id = 0  # PAD_TOKEN

    def _pad_matrix(rows: List[List[int]], width: int) -> torch.Tensor:
        out = torch.zeros(len(rows), width, dtype=torch.long)
        for i, r in enumerate(rows):
            if r:
                out[i, : len(r)] = torch.tensor(r, dtype=torch.long)
        return out

    entity_ids = _pad_matrix(seq_ent, max_t)
    attr_ids = _pad_matrix(seq_attr, max_t)
    value_ids = _pad_matrix(seq_val, max_t)
    type_ids = _pad_matrix(seq_type, max_t)
    bucket_ids = _pad_matrix(seq_bucket, max_t)
    struct_entity_ids = _pad_matrix(seq_struct_entity, max_t)
    triple_entity_ids = _pad_matrix(seq_triple_entity, max_t)
    hol_positions = _pad_matrix(hol_pos, max_e)

    # padding mask：位置 >= 真实长度
    triple_lens = torch.tensor([len(x) for x in seq_ent], dtype=torch.long)
    entity_lens = torch.tensor([len(x) for x in hol_pos], dtype=torch.long)
    ar = torch.arange(max_t).unsqueeze(0)
    triple_pad_mask = ar >= triple_lens.unsqueeze(1)
    ar_e = torch.arange(max_e).unsqueeze(0)
    entity_pad_mask = ar_e >= entity_lens.unsqueeze(1)

    # ---- 4. GT 序列 ----
    # 论文的层次结构：实体序列 E 与三元组序列 K 是"macro 对 micro"的关系——
    # 第 t 个实体拥有第 t 组三元组。为让 Eq.14 的 `map(K_t) - E_t` 有意义，
    # 这里把 GT 实体按**它们在 GT 三元组序列中首次出现的顺序**排列，
    # 并把三元组按所属实体**分组重排**（组内保持原 content plan 顺序）。
    #
    # 原始 content plan 的三元组顺序本身已经是按实体分组的（实测：LeBron 的
    # 3 条紧跟 Kevin_Love 的 3 条），但**实体首次出现的顺序**与
    # `Sample.gt_entity_idx`（按实体 id 排序）不一定一致，
    # 因此需要按首次出现顺序重排实体，并把三元组重组为对应顺序。
    gt_ent_rows: List[List[int]] = []
    gt_tri_rows: List[List[int]] = []
    gt_owner_rows: List[List[int]] = []
    for s in samples:
        # 结构序列中每个实体首个三元组的位置
        # 结构序列布局：每实体先 1 个 [HOL]，再跟它的三元组
        offset = 0
        entity_first_pos: Dict[int, int] = {}
        for e_id, (start, end) in enumerate(s.entity_spans):
            entity_first_pos[e_id] = offset + 1      # 跳过 [HOL]
            offset += 1 + (end - start)

        # 三元组下标 -> 结构序列位置
        def _pos(triple_idx: int) -> Optional[int]:
            e_id = s.triples[triple_idx].entity_id
            start, _end = s.entity_spans[e_id]
            return entity_first_pos[e_id] + (triple_idx - start)

        # 按实体分组 GT 三元组，保持 content plan 内的原始相对顺序，
        # 实体按首次出现顺序排列。
        groups: Dict[int, List[int]] = {}
        order: List[int] = []
        for ti in s.gt_triple_idx:
            e_id = s.triples[ti].entity_id
            if e_id not in groups:
                groups[e_id] = []
                order.append(e_id)
            groups[e_id].append(_pos(ti))

        gt_ent_rows.append(order)
        gt_tri_rows.append([p for e in order for p in groups[e]])
        # 每个 GT 三元组所属的实体 id（用于 Eq.14 匹配损失与 constrained 约束）
        gt_owner_rows.append([e for e in order for _ in groups[e]])

    if max_gt_entities is not None:
        gt_ent_rows = [r[:max_gt_entities] for r in gt_ent_rows]
    if max_gt_triples is not None:
        gt_tri_rows = [r[:max_gt_triples] for r in gt_tri_rows]
        gt_owner_rows = [r[:max_gt_triples] for r in gt_owner_rows]

    max_ge = max((len(r) for r in gt_ent_rows), default=0)
    max_gt = max((len(r) for r in gt_tri_rows), default=0)

    gt_entities = _pad_matrix(gt_ent_rows, max_ge)
    gt_triples = _pad_matrix(gt_tri_rows, max_gt)
    gt_triple_owner = _pad_matrix(gt_owner_rows, max_gt)

    # -1 表示 padding
    gt_entities = torch.where(
        torch.arange(max_ge).unsqueeze(0) < torch.tensor(
            [len(r) for r in gt_ent_rows], dtype=torch.long
        ).unsqueeze(1),
        gt_entities, torch.full_like(gt_entities, -1),
    )
    gt_triples = torch.where(
        torch.arange(max_gt).unsqueeze(0) < torch.tensor(
            [len(r) for r in gt_tri_rows], dtype=torch.long
        ).unsqueeze(1),
        gt_triples, torch.full_like(gt_triples, -1),
    )
    gt_triple_owner = torch.where(
        torch.arange(max_gt).unsqueeze(0) < torch.tensor(
            [len(r) for r in gt_owner_rows], dtype=torch.long
        ).unsqueeze(1),
        gt_triple_owner, torch.full_like(gt_triple_owner, -1),
    )

    # Eq.14 normalizes by candidate entity count p, not the number of GT selections.
    num_entities = entity_lens.clone()

    return Batch(
        entity_ids=entity_ids,
        attr_ids=attr_ids,
        value_ids=value_ids,
        type_ids=type_ids,
        bucket_ids=bucket_ids,
        struct_entity_ids=struct_entity_ids,
        hol_positions=hol_positions,
        triple_entity_ids=triple_entity_ids,
        triple_pad_mask=triple_pad_mask,
        entity_pad_mask=entity_pad_mask,
        gt_entities=gt_entities,
        gt_triples=gt_triples,
        gt_triple_owner=gt_triple_owner,
        num_entities=num_entities,
        sample_ids=[s.sample_id for s in samples],
        targets=[s.target for s in samples],
    )
