"""RotoWire-FG 数据管线。

数据来源：Wang (2019) *Revisiting Challenges in Data-to-Text Generation with Fact Grounding*
的 ``new_ncpcc`` 预处理产物（https://github.com/wanghm92/rw_fg）。

文件格式
--------
``src_<split>.norm.trim.ncp.txt``
    每行一个样本（一场比赛），行内用空格分隔出若干"记录"(record)。
    每条记录形如 ``<value>￨<name>￨<attribute>￨<team>``（DELIM = '￨'）。
    前 4 条是特殊前缀记录：``<unk>`` / ``<blank>`` / ``<s>`` / ``</s>``。

``<split>_content_plan_ids.ncp.txt``
    每行是该样本的 **ground-truth content plan**，即被选中的记录在 src 行中的下标。
    这就是知识提取模块的监督信号（对应论文的 Knowledge Plan）。

``<split>_content_plan_tks.txt``
    content plan 的字符串形式（由 ``create_content_plan_from_index.py`` 生成）。

``tgt_<split>.norm.filter.mwe.trim.txt``
    目标文本（ground-truth summary）。

两层结构映射
------------
- 高阶层实体 entity：球员名（PLAYER_NAME）或球队名（TEAM-NAME 的 name 字段）。
- 低阶层三元组 triple：``<entity_name, attribute_name, attribute_value>``，
  其中 attribute 取记录的 attribute 字段，attribute_value 取记录的 value 字段。
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from .schema import Sample, Triple

DELIM = "￨"

# 特殊前缀记录（不属于任何实体）
PREFIX_RECORDS = {"<unk>", "<blank>", "<s>", "</s>"}

# 球员级属性（每个球员 20 条记录）
PLAYER_ATTRS = (
    "PLAYER_NAME",
    "START_POSITION",
    "MIN",
    "PTS",
    "FGM",
    "FGA",
    "FG_PCT",
    "FG3M",
    "FG3A",
    "FG3_PCT",
    "FTM",
    "FTA",
    "FT_PCT",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "TOV",
    "STL",
    "BLK",
    "PF",
)

# 球队级属性
TEAM_ATTR_PREFIX = "TEAM-"


def _is_special(record: str) -> bool:
    return record.split(DELIM)[0] in PREFIX_RECORDS


def parse_records(src_line: str) -> Tuple[List[Tuple[str, str, str, str]], List[int]]:
    """把一行 src 解析为 (value, name, attribute, team) 四元组列表 + 原始下标列表。

    特殊前缀记录被剔除，但**保持原始下标的对应关系**：
    返回的 ``raw_positions[i]`` 是第 i 条有效记录在 src 原始序列中的下标。
    需要这个映射是因为 content plan 的 id 索引的是**包含**前缀记录的原始序列
    （实测偏移量为 0，见 ``scripts/verify_alignment.py``）。
    """
    out = []
    raw_positions = []
    for raw_idx, rec in enumerate(src_line.split()):
        if _is_special(rec):
            continue
        parts = rec.split(DELIM)
        if len(parts) != 4:
            continue
        out.append((parts[0], parts[1], parts[2], parts[3]))
        raw_positions.append(raw_idx)
    return out, raw_positions


def _attr_type(attribute: str) -> str:
    """属性类别：``TEAM-*`` -> ``TEAM``，``PLAYER_NAME`` -> ``PLAYER``，其余用大写短名。"""
    if attribute.startswith(TEAM_ATTR_PREFIX):
        return "TEAM"
    if attribute == "PLAYER_NAME":
        return "PLAYER"
    return attribute


def _is_numeric_value(value: str) -> bool:
    v = value.strip()
    if not v or v == "N/A":
        return False
    try:
        float(v)
        return True
    except ValueError:
        return False


def build_sample(
    sample_id: int,
    src_line: str,
    plan_ids: Optional[List[int]],
    target: str = "",
) -> Sample:
    """把一条 src 记录 + content plan 转换为统一的 :class:`Sample`。

    实体分组规则：
    - 球员：同一 ``name`` 且带 ``PLAYER_NAME`` 属性记录 -> 一个球员实体。
    - 球队：同一 ``name`` 且带 ``TEAM-*`` 属性记录 -> 一个球队实体。

    同一 ``name`` 在 HOME/AWAY 两队都出现时（如球员跨队转会、或球队别名重复），
    按 ``(name, team)`` 分组，避免把两队的同名记录混在一起。
    """
    records, raw_positions = parse_records(src_line)
    raw_to_parsed = {raw: parsed for parsed, raw in enumerate(raw_positions)}

    # ---- 实体分组：(name, team) -> parsed record indices ----
    groups: Dict[Tuple[str, str], List[int]] = {}
    order: List[Tuple[str, str]] = []
    for i, (_value, name, _attribute, team) in enumerate(records):
        key = (name, team)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(i)

    sample = Sample(sample_id=sample_id, target=target)

    # ---- 建实体与三元组 ----
    triple_index_by_record: Dict[int, int] = {}
    for entity_id, key in enumerate(order):
        name, team = key
        sample.entities.append(name)
        start = len(sample.triples)
        for rec_i in groups[key]:
            value, rname, attribute, rteam = records[rec_i]
            t = Triple(
                entity_id=entity_id,
                entity_name=name,
                attr_name=attribute,
                attr_value=value,
                attr_type=_attr_type(attribute),
                record_str=f"{value}{DELIM}{rname}{DELIM}{attribute}{DELIM}{rteam}",
                is_numeric=_is_numeric_value(value),
            )
            triple_index_by_record[rec_i] = len(sample.triples)
            sample.triples.append(t)
        sample.entity_spans.append((start, len(sample.triples)))

    # ---- 标注：content plan -> 三元组下标 / 实体下标 ----
    # plan id 索引的是 src 行中**原始**记录序列（含 4 条前缀记录），
    # 实测偏移量为 0（scripts/verify_alignment.py 验证 1125/1125 全匹配）。
    if plan_ids:
        gt_triples, gt_entities = [], []
        for pid in plan_ids:
            parsed_idx = raw_to_parsed.get(pid)
            if parsed_idx is None:
                continue
            t_idx = triple_index_by_record.get(parsed_idx)
            if t_idx is None:
                continue
            gt_triples.append(t_idx)
            e_id = sample.triples[t_idx].entity_id
            if e_id not in gt_entities:
                gt_entities.append(e_id)
        sample.gt_triple_idx = gt_triples
        sample.gt_entity_idx = sorted(gt_entities)

    return sample


def _resolve_paths(data_root: str, split: str) -> Tuple[str, str, str]:
    """定位一个 split 的 (src, plan_ids, tgt) 文件路径。

    同时支持两套命名：
    - 官方 ``new_ncpcc``：``src_<split>.norm.trim.ncp.txt`` /
      ``<split>_content_plan_ids.ncp.txt`` / ``tgt_<split>.norm.filter.mwe.trim.txt``
    - 本地重划分（``scripts/split_valid.py`` 产物）：``src.txt`` /
      ``plan_ids.txt`` / ``tgt.txt``
    """
    d = os.path.join(data_root, split)
    official = (
        os.path.join(d, f"src_{split}.norm.trim.ncp.txt"),
        os.path.join(d, f"{split}_content_plan_ids.ncp.txt"),
        os.path.join(d, f"tgt_{split}.norm.filter.mwe.trim.txt"),
    )
    if os.path.exists(official[0]):
        return official
    local = (
        os.path.join(d, "src.txt"),
        os.path.join(d, "plan_ids.txt"),
        os.path.join(d, "tgt.txt"),
    )
    if os.path.exists(local[0]):
        return local
    raise FileNotFoundError(
        f"在 {d} 下找不到 src 文件（官方命名与本地命名均未命中）"
    )


def load_split(
    data_root: str,
    split: str,
    with_target: bool = True,
    limit: Optional[int] = None,
) -> List[Sample]:
    """加载一个数据划分。

    Args:
        data_root: 数据根目录。两种布局均支持：
            - 实验视图（``data/rebuild_rotowire_fg_ablation_all_present``），
              含 train/valid/test 子目录；
            - 本地重划分（``data/local``），含 train/val/test 子目录。
        split: ``train`` / ``valid`` / ``val`` / ``test``。
        with_target: 是否读取目标文本。
        limit: 只取前 N 条（调试用）。
    """
    src_path, plan_path, tgt_path = _resolve_paths(data_root, split)

    with open(src_path, encoding="utf-8") as f:
        src_lines = [ln.rstrip("\n") for ln in f]
    with open(plan_path, encoding="utf-8") as f:
        plan_lines = [ln.strip() for ln in f]

    targets: List[str] = []
    if with_target and os.path.exists(tgt_path):
        with open(tgt_path, encoding="utf-8") as f:
            targets = [ln.rstrip("\n") for ln in f]

    samples: List[Sample] = []
    for i, src_line in enumerate(src_lines):
        if not src_line.strip():
            continue
        if limit is not None and len(samples) >= limit:
            break
        ids = [int(x) for x in plan_lines[i].split()] if i < len(plan_lines) else []
        tgt = targets[i] if i < len(targets) else ""
        samples.append(build_sample(i, src_line, ids, tgt))
    return samples
