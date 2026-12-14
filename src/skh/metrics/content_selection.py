"""评测指标。

**Content Selection (CS)** —— 论文 Table V / VI 的主指标。

论文 §VI-A 的定义是从**生成文本**中抽取三元组，与 GT 文本抽取的三元组比较。
那需要额外的 knowledge extractor（论文用 CNN+LSTM ensemble）+ 完整的
LM 微调链路。

本复现聚焦的是 **Hunter 本身**（知识提取模块），因此这里采用**直接指标**：

    预测的三元组索引集合  vs  GT content plan 的三元组索引集合

这两者都在同一张表的同一套下标空间里（王Wang 2019 的 content plan 就是
"从表格记录中选出的子集"），因此集合 P/R/F1 是对"知识选择准确性"的
**直接且无代理误差**的度量——比从生成文本反抽取更严格、更干净。

同时提供：
    - **Entity-level P/R/F1**：实体分支的预测精度。
    - **匹配损失等价指标**：预测三元组所属实体与实体分支预测是否一致。
    - **Ordered / set-level 指标**：是否考虑顺序（对应论文 CO 的思路，
      但因缺乏 DLD 实现细节，只提供集合版本作为参考）。

论文 Table V/VI 的目标数值（CS F1%）：
    Plain Transformer Encoder            51.11
    + Entity-Aware                       52.71
    + Entity-Aware + 1 LG fusion         54.07
    + Entity-Aware + 2 LG fusion         54.49
    Only Triple Loss                     54.49
    + Entity Loss                        57.03
    + Entity Loss + Matching Loss        57.25
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple


@dataclass
class PRF:
    """Precision / Recall / F1 的容器。"""

    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    support: int = 0          # GT 元素总数（macro 平均的分母）
    n_pred: int = 0           # 预测元素总数

    def as_dict(self, prefix: str = "") -> Dict[str, float]:
        return {
            f"{prefix}precision": self.precision,
            f"{prefix}recall": self.recall,
            f"{prefix}f1": self.f1,
            f"{prefix}support": self.support,
            f"{prefix}n_pred": self.n_pred,
        }

    def __repr__(self) -> str:
        return (
            f"P={self.precision * 100:.2f} R={self.recall * 100:.2f} "
            f"F1={self.f1 * 100:.2f} (n={self.support})"
        )


def prf_from_counts(tp: int, n_pred: int, n_gt: int) -> PRF:
    """由计数计算 P/R/F1。"""
    p = tp / n_pred if n_pred > 0 else 0.0
    r = tp / n_gt if n_gt > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return PRF(precision=p, recall=r, f1=f1, support=n_gt, n_pred=n_pred)


def set_prf(pred_sets: Sequence[Set[int]], gt_sets: Sequence[Set[int]]) -> PRF:
    """集合级 P/R/F1，**按样本累加计数后统一计算**（micro-average）。

    论文的 CS 指标在 Wang (2019) 中是 "micro-averaged over the dataset"，
    这里与之一致。

    Args:
        pred_sets: 每个样本预测的集合。
        gt_sets: 每个样本的 GT 集合。
    """
    tp = n_pred = n_gt = 0
    for pred, gt in zip(pred_sets, gt_sets):
        tp += len(pred & gt)
        n_pred += len(pred)
        n_gt += len(gt)
    return prf_from_counts(tp, n_pred, n_gt)


def sample_prf(pred_sets: Sequence[Set[int]], gt_sets: Sequence[Set[int]]) -> PRF:
    """样本级 P/R/F1（macro-average），每个样本先算 F1 再平均。

    与 :func:`set_prf` 的区别：macro 平均对"样本内选得少但全对"的惩罚更重，
    且不会让大 GT 样本主导结果。两种都报出来，便于对比。
    """
    if not pred_sets:
        return PRF()
    ps, rs, fs = [], [], []
    for pred, gt in zip(pred_sets, gt_sets):
        tp = len(pred & gt)
        p = tp / len(pred) if pred else 0.0
        r = tp / len(gt) if gt else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        ps.append(p)
        rs.append(r)
        fs.append(f1)
    n = len(ps)
    return PRF(
        precision=sum(ps) / n,
        recall=sum(rs) / n,
        f1=sum(fs) / n,
        support=sum(len(g) for g in gt_sets),
        n_pred=sum(len(p) for p in pred_sets),
    )


def entity_hierarchy_accuracy(
    pred_triples: Sequence[Set[int]],
    pred_entities: Sequence[Set[int]],
    gt_triples: Sequence[Set[int]],
    gt_entities: Sequence[Set[int]],
    triple_entity_ids: Sequence[Sequence[int]],
) -> PRF:
    """层级一致性：预测三元组所属实体是否落在预测实体集合内。

    这是 Eq.14 匹配损失在推理期的"硬"版本——匹配损失用的是顺序对齐，
    这里比较三元组映射出的实体集合与预测实体集合，语义更宽松。
    recall 的分母是预测实体集合大小，衡量预测实体被三元组覆盖的比例。
    """
    tp = n_pred = n_gt = 0
    for pt, pe, gt, ge, teids in zip(
        pred_triples, pred_entities, gt_triples, gt_entities, triple_entity_ids
    ):
        # 预测三元组映射到实体
        mapped = {teids[i] for i in pt if 0 <= i < len(teids) and teids[i] >= 0}
        correct = mapped & pe
        tp += len(correct)
        n_pred += len(mapped)
        n_gt += len(pe)
    return prf_from_counts(tp, n_pred, n_gt)


@dataclass
class EvalResult:
    """一次评测的完整结果。"""

    cs_micro: PRF = field(default_factory=PRF)
    cs_macro: PRF = field(default_factory=PRF)
    entity_micro: PRF = field(default_factory=PRF)
    entity_macro: PRF = field(default_factory=PRF)
    hierarchy: PRF = field(default_factory=PRF)
    n_samples: int = 0
    extra: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, float]:
        d: Dict[str, float] = {}
        d.update(self.cs_micro.as_dict("cs_micro_"))
        d.update(self.cs_macro.as_dict("cs_macro_"))
        d.update(self.entity_micro.as_dict("entity_micro_"))
        d.update(self.entity_macro.as_dict("entity_macro_"))
        d.update(self.hierarchy.as_dict("hier_"))
        d["n_samples"] = self.n_samples
        d.update(self.extra)
        return d

    def summary(self) -> str:
        return (
            f"CS(micro) {self.cs_micro} | CS(macro) {self.cs_macro} | "
            f"Entity(micro) {self.entity_micro} | hier {self.hierarchy}"
        )


def evaluate_predictions(
    pred_triples: Sequence[Set[int]],
    pred_entities: Sequence[Set[int]],
    gt_triples: Sequence[Set[int]],
    gt_entities: Sequence[Set[int]],
    triple_entity_ids: Sequence[Sequence[int]],
) -> EvalResult:
    """汇总一次评测的全部指标。"""
    res = EvalResult(n_samples=len(pred_triples))
    res.cs_micro = set_prf(pred_triples, gt_triples)
    res.cs_macro = sample_prf(pred_triples, gt_triples)
    res.entity_micro = set_prf(pred_entities, gt_entities)
    res.entity_macro = sample_prf(pred_entities, gt_entities)
    res.hierarchy = entity_hierarchy_accuracy(
        pred_triples, pred_entities, gt_triples, gt_entities, triple_entity_ids
    )
    return res
