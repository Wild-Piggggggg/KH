"""统一数据表示 (task-agnostic schema).

论文的两层知识架构：
  高阶层 (high-level)  : 实体 entity        e.g. "Brook Lopez", "Nets"
  低阶层 (low-level)   : 知识三元组 triple   <entity_name, attribute_name, attribute_value>

本模块定义与具体数据集无关的容器，使得 RotoWire (表格) 与 KdConv (知识图谱)
可以喂入同一套模型 —— 这是论文 "task-agnostic" 的实现基础。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Triple:
    """一条低阶层知识三元组。

    Attributes:
        entity_id: 所属实体在 Sample.entities 中的下标。
        entity_name: 实体名称（可读，用于模板转换与调试）。
        attr_name: 属性名，如 "PTS" / "TEAM-NAME"。
        attr_value: 属性值，如 "26" / "Nets"。
        attr_type: 属性类别（RotoWire 中即 attr_name 的类型前缀，如 "TEAM" / "PLAYER"）。
        record_str: 原始记录字符串（形如 "Robert_Covington￨PTS￨HOME 30"），
                    用于与 Wang (2019) 的 content plan 保持一致。
        is_numeric: 属性值是否为数值型。
    """

    entity_id: int
    entity_name: str
    attr_name: str
    attr_value: str
    attr_type: str = ""
    record_str: str = ""
    is_numeric: bool = False

    @property
    def key(self) -> tuple:
        """用于去重/匹配的规范化 key。"""
        return (self.entity_name, self.attr_name, self.attr_value)


@dataclass
class Sample:
    """一个知识增强文本生成的样本。

    Attributes:
        sample_id: 样本 id（对应 RotoWire 的行号）。
        entities: 高阶层实体列表（保序）。
        triples: 低阶层三元组列表，按实体分组（同一实体的三元组连续存放）。
        entity_spans: 每个实体在 triples 中占用的 [start, end) 区间。
        gt_entity_idx: 标注为"应被选中"的实体下标（高阶层标签）。
        gt_triple_idx: 标注为"应被选中"的三元组下标（低阶层标签）。
        target: 目标文本（ground-truth summary）。
        context: 上下文（数值表任务下为空）。
    """

    sample_id: int
    entities: List[str] = field(default_factory=list)
    triples: List[Triple] = field(default_factory=list)
    entity_spans: List[tuple] = field(default_factory=list)
    gt_entity_idx: List[int] = field(default_factory=list)
    gt_triple_idx: List[int] = field(default_factory=list)
    target: str = ""
    context: str = ""

    @property
    def num_entities(self) -> int:
        return len(self.entities)

    @property
    def num_triples(self) -> int:
        return len(self.triples)

    def entity_of_triple(self, triple_idx: int) -> int:
        """返回某三元组所属的实体下标。"""
        return self.triples[triple_idx].entity_id

    def gt_entity_set(self) -> set:
        return set(self.gt_entity_idx)

    def gt_triple_set(self) -> set:
        return set(self.gt_triple_idx)
