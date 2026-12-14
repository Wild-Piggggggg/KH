"""预训练语义向量作为 embedding 初始化的工具模块。

背景
----
论文 §IV-A 明确写 embedding "from randomly initialized states"，即当前
实现（``embeddings.py`` 的四路 ``nn.Embedding``）是论文设定的复现。

本模块提供一条**可选的旁路**：用预训练语言模型把词表里的字符串编码成语义
向量，投影到 ``d_model``，再用来**初始化**那些 embedding 表。它不是把一个
预训练编码器接进前向图——运行时开销为零，模型结构与论文完全一致，只是初始
权重的来源不同。

为什么值得试
------------
实测（``data/local``，train/val/test = 900/112/113）：

- 词表仅 1190 个 token（实体名 906 / 属性名 61 / 唯一数值 147 / 其余非数值 976），
  词表极小，所以离线一次性编码就够了，不需要在线跑 BERT。
- 18.0% 的测试实体在训练集从未出现（9156/70738 条三元组涉及未见实体），
  随机初始化对这些 token 完全没有泛化能力。
- 属性名之间存在明显的语义关系（``REB``/``OREB``/``DREB``），随机初始化需要
  靠训练把这些关系学出来。

关键的坑：表面形式
------------------
预训练模型不认识 ``Greivis_Vasquez`` / ``FG_PCT`` / ``TEAM-PTS_QTR_DIFF-FIRST``
这类符号化表面形式，必须先转成自然语言短语（``Greivis Vasquez`` /
``field goal percentage`` / ``team points difference first quarter``）。
:data:`ATTRIBUTE_GLOSSARY` 就是干这个的。

数值不能走这条路
----------------
实测 MiniLM 上 ``26``↔``7`` 的余弦相似度 0.58、``26``↔``0.462`` 只有 0.31
——相似度反映的是字符串长度而非量级，纯属噪声。数值型属性值继续由
``embeddings.py`` 的分桶通道处理，**不参与**预训练初始化。

投影
----
用 **分通道** PCA（而非随机投影）把 ``hidden_size`` 降到 ``d_model``：PCA 保住了
预训练空间里方差最大的方向，随机投影则会丢信息、加噪声。分通道是因为四路
embedding 表的参数彼此独立，合并做 PCA 会让 token 数多的通道主导主成分。

投影后的向量**整体缩放**到标准差 1.0，与 ``nn.Embedding`` 默认的 ``N(0, 1)``
初始尺度对齐，避免"初始 embedding 幅度远小于随机初始化"导致的前期训练动力
学变化。

**不做逐维白化**：实测 PCA 各维 std 相差可达 100 倍，逐维除以 std 会把承载
语义差异的低方差维度放大 3~4 倍，attr 通道 ``REB``↔``OREB`` 的余弦相似度
会从 0.621 塌缩到 -0.017（所有相似度变成同一个值）。语义保留远比尺度均匀
重要——尺度失衡由后续可训练的 MLP / attention 层自行适应。

编码器选择
----------
项目里先后用过两类预训练编码器，二者的**池化方式不同**，不能混用：

==========================  ==========  ==========  ===================
模型                        hidden      池化        padding
==========================  ==========  ==========  ===================
``all-mpnet-base-v2``       768         mean        right
``Qwen3-Embedding-0.6B``    1024        last_token  left
==========================  ==========  ==========  ===================

Qwen3-Embedding 是 **decoder-only** 模型，官方推荐的句向量取法是
**last-token pooling**（取序列最后一个非 padding token 的隐状态），且
tokenizer 必须设 ``padding_side='left'``——否则"最后一个 token"取到的是
padding 位置，句向量完全错乱，**且不会报错**，只会让语义静默变差。

实测（6 个属性名，``REB↔OREB`` 应高、``REB↔TEAM-NAME`` 应低）：

===============  ===========  ===============  ==============
池化             REB↔OREB     REB↔TEAM-NAME     相似度范围
===============  ===========  ===============  ==============
``last_token``   0.717        0.661             [0.454, 0.898]
``mean``         0.791        0.816             [0.619, 0.914]
``cls``          0.067        **1.000**         [0.052, 1.000]
===============  ===========  ===============  ==============

``cls`` 直接崩掉，``mean`` 让两个不同属性几乎重合——**只有 ``last_token`` 可用**。

因此 :func:`encode_texts` 按模型名自动选择池化策略（见 :data:`ENCODER_SPECS`），
也可以用 ``pooling`` 参数显式覆盖。

各向异性
--------
Qwen3-Embedding 是 instruction-tuned **检索**模型，其训练目标会**主动压缩**
无关文本之间的距离。实测它在 12 个 NBA 属性名上的语义区分度
（相关对均值 − 无关对均值）只有 **0.026**，而 mpnet 是 **0.230**——差 9 倍。

这是**模型固有属性**，投影侧无法修复（实测白化、去公共主方向、中心化均无效，
详见 ``PRETRAINED_EMB.md``）。:func:`remove_common_direction` 保留该能力以备
其它模型使用，但在 Qwen3 上实测无增益。

指令前缀（instruction）
----------------------
Qwen3-Embedding 支持给 **query** 侧加一句任务指令（``Instruct: ...\\nQuery: ...``），
官方数据显示检索场景能提升 1%~5%。

但本项目的用法是**对称的 token→token 相似度**（词表里的 token 两两比语义），
既不是 query→document 检索，也不是非对称的 STS 配对。这种场景给两侧都加
指令没有意义；两侧加**不同**指令还会人为引入方向性偏置——而下游的 PCA
投影依赖余弦相似度结构，偏置会污染主成分。

所以默认**不加指令**（``instruct=None``）。保留该参数是为了将来做
非对称任务（如"给属性名检索相关属性值"）时可以直接启用。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

# --------------------------------------------------------------------------
# 表面形式归一化
# --------------------------------------------------------------------------

#: 属性名的自然语言释义。RotoWire 的属性名是缩写代码，预训练模型不认识，
#: 直接编码得不到有用的语义。key 必须与数据里的原始属性名逐字一致。
ATTRIBUTE_GLOSSARY: Dict[str, str] = {
    # ---- 球员级 ----
    "AST": "assists",
    "BLK": "blocks",
    "DREB": "defensive rebounds",
    "FG3A": "three point field goal attempts",
    "FG3M": "three point field goals made",
    "FG3_PCT": "three point field goal percentage",
    "FGA": "field goal attempts",
    "FGM": "field goals made",
    "FG_PCT": "field goal percentage",
    "FTA": "free throw attempts",
    "FTM": "free throws made",
    "FT_PCT": "free throw percentage",
    "MIN": "minutes played",
    "OREB": "offensive rebounds",
    "PF": "personal fouls",
    "PLAYER_NAME": "player name",
    "PTS": "points",
    "REB": "rebounds",
    "START_POSITION": "starting position",
    "STL": "steals",
    "TOV": "turnovers",
    # ---- 球队级 ----
    "TEAM-ALIAS": "team alias",
    "TEAM-ARENA": "arena name",
    "TEAM-AST": "team assists",
    "TEAM-BLK": "team blocks",
    "TEAM-CITY": "team city",
    "TEAM-DREB": "team defensive rebounds",
    "TEAM-FG3A": "team three point field goal attempts",
    "TEAM-FG3M": "team three point field goals made",
    "TEAM-FG3_PCT": "team three point field goal percentage",
    "TEAM-FGA": "team field goal attempts",
    "TEAM-FGM": "team field goals made",
    "TEAM-FG_PCT": "team field goal percentage",
    "TEAM-FTA": "team free throw attempts",
    "TEAM-FTM": "team free throws made",
    "TEAM-FT_PCT": "team free throw percentage",
    "TEAM-LOSSES": "team losses",
    "TEAM-NAME": "team name",
    "TEAM-OREB": "team offensive rebounds",
    "TEAM-PTS": "team points",
    "TEAM-PTS_HALF-FIRST": "team points in the first half",
    "TEAM-PTS_HALF-SECOND": "team points in the second half",
    "TEAM-PTS_HALF_DIFF-FIRST": "team points difference in the first half",
    "TEAM-PTS_HALF_DIFF-SECOND": "team points difference in the second half",
    "TEAM-PTS_QTR-1to3": "team points in quarters 1 to 3",
    "TEAM-PTS_QTR-2to4": "team points in quarters 2 to 4",
    "TEAM-PTS_QTR1": "team points in the first quarter",
    "TEAM-PTS_QTR2": "team points in the second quarter",
    "TEAM-PTS_QTR3": "team points in the third quarter",
    "TEAM-PTS_QTR4": "team points in the fourth quarter",
    "TEAM-PTS_QTR_DIFF-FIRST": "team points difference in the first quarter",
    "TEAM-PTS_QTR_DIFF-FOURTH": "team points difference in the fourth quarter",
    "TEAM-PTS_QTR_DIFF-SECOND": "team points difference in the second quarter",
    "TEAM-PTS_QTR_DIFF-THIRD": "team points difference in the third quarter",
    "TEAM-PTS_SUM-BENCH": "team bench points",
    "TEAM-PTS_SUM-START": "team starting lineup points",
    "TEAM-PTS_TOTAL_DIFF": "team total points difference",
    "TEAM-REB": "team rebounds",
    "TEAM-STL": "team steals",
    "TEAM-TOV": "team turnovers",
    "TEAM-WINS": "team wins",
}

#: 属性类型（``_attr_type`` 的输出）的自然语言释义。
TYPE_GLOSSARY: Dict[str, str] = {
    "PLAYER": "player",
    "TEAM": "team",
    "NONE": "none",
}

#: 特殊 token：不参与预训练编码（保持随机初始化）。
SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[HOL]")


# --------------------------------------------------------------------------
# 编码器规格
# --------------------------------------------------------------------------

#: 预训练编码器的默认池化策略。
#:
#: - ``mean``：BERT 类（encoder-only）模型，官方 sentence-transformers 默认。
#: - ``last_token``：decoder-only 模型（Qwen3-Embedding 等）的官方取法。
#:
#: 池化方式选错会导致句向量完全错乱，且**不会报错**，只会让语义静默变差，
#: 所以这里用一张表把「模型 -> 池化 + padding_side」固化下来。
ENCODER_SPECS: Dict[str, Dict[str, str]] = {
    "sentence-transformers/all-mpnet-base-v2": {
        "pooling": "mean", "padding_side": "right",
    },
    "sentence-transformers/all-MiniLM-L6-v2": {
        "pooling": "mean", "padding_side": "right",
    },
    "BAAI/bge-base-en-v1.5": {
        "pooling": "cls", "padding_side": "right",
    },
    "Qwen/Qwen3-Embedding-0.6B": {
        "pooling": "last_token", "padding_side": "left",
    },
}

#: 本地模型目录（离线可用）。``model_name`` 传这些路径时按同一套规格处理。
LOCAL_MODEL_DIRS: Dict[str, Dict[str, str]] = {
    "/home/pengzegao/models/Qwen3-Embedding-0.6B": {
        "pooling": "last_token", "padding_side": "left",
    },
}


def resolve_encoder_spec(model_name: str) -> Dict[str, str]:
    """查出某个模型的池化方式与 padding_side。

    优先按**完整路径**匹配（本地目录），再按 HF repo id 匹配，最后按模型名
    的 basename 匹配（如 ``Qwen3-Embedding-0.6B``）。

    Args:
        model_name: HF 模型名或本地路径。

    Returns:
        ``{"pooling": ..., "padding_side": ...}``；未知模型回退到
        ``{"pooling": "mean", "padding_side": "right"}``（BERT 类默认）。
    """
    default = {"pooling": "mean", "padding_side": "right"}
    if model_name in LOCAL_MODEL_DIRS:
        return dict(LOCAL_MODEL_DIRS[model_name])
    if model_name in ENCODER_SPECS:
        return dict(ENCODER_SPECS[model_name])
    # basename 匹配（本地目录名与 repo 名一致的情况）
    base = model_name.rstrip("/").split("/")[-1]
    for spec in (LOCAL_MODEL_DIRS, ENCODER_SPECS):
        for key, val in spec.items():
            if key.rstrip("/").split("/")[-1] == base:
                return dict(val)
    return default


def normalize_name(name: str) -> str:
    """把实体名转成自然语言表面形式。

    ``Greivis_Vasquez`` -> ``Greivis Vasquez``
    ``Air_Canada_Center`` -> ``Air Canada Center``
    ``Al-Farouq_Aminu`` -> ``Al Farouq Aminu``
    """
    return name.replace("_", " ").replace("-", " ").strip()


def attribute_surface(attr: str) -> str:
    """属性名的自然语言表面形式。"""
    if attr in ATTRIBUTE_GLOSSARY:
        return ATTRIBUTE_GLOSSARY[attr]
    # 未收录的属性：退化为分隔符转空格
    return attr.replace("_", " ").replace("-", " ").strip()


def type_surface(type_name: str) -> str:
    """属性类型的自然语言表面形式。"""
    if type_name in TYPE_GLOSSARY:
        return TYPE_GLOSSARY[type_name]
    # ``_attr_type`` 对多数属性直接返回属性名本身
    return attribute_surface(type_name)


def value_surface(value: str) -> str:
    """属性值的自然语言表面形式。

    非数值属性值绝大多数是球员名 / 队名 / 城市 / 场馆名，因此按名字归一化即可。
    """
    return normalize_name(value)


def is_numeric_token(token: str) -> bool:
    """判断 token 是否是数值型属性值（这类 token 不参与预训练初始化）。"""
    v = token.strip()
    if not v or v == "N/A":
        return False
    try:
        float(v)
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------
# 通道 -> 表面形式
# --------------------------------------------------------------------------

#: embedding 的四个通道名（与 ``embeddings.py`` 的四路 embedding 一一对应）。
CHANNELS: Tuple[str, ...] = ("entity", "attr", "value", "type")


def collect_channel_tokens(samples: Iterable) -> Dict[str, Set[str]]:
    """统计每个通道真正被用到的 token。

    四个通道虽然共用同一张词表，但各自查询的 token 集合不同：
    entity 通道查的是实体名，attr 通道查的是属性名……所以**每个通道需要
    自己的表面形式映射**，不能共用一套。

    Args:
        samples: :class:`skh.data.schema.Sample` 序列。

    Returns:
        ``{channel: set(token)}``。
    """
    ch: Dict[str, Set[str]] = {c: set() for c in CHANNELS}
    for s in samples:
        for t in s.triples:
            ch["entity"].add(t.entity_name)
            ch["attr"].add(t.attr_name)
            ch["value"].add(t.attr_value)
            ch["type"].add(t.attr_type or "NONE")
    return ch


def channel_text(channel: str, token: str) -> Optional[str]:
    """给出某个通道下某个 token 的编码文本。

    Returns:
        文本；``None`` 表示该 token 不参与预训练编码（保持随机初始化）。
    """
    if token in SPECIAL_TOKENS:
        return None
    if channel == "entity":
        return normalize_name(token)
    if channel == "attr":
        return attribute_surface(token)
    if channel == "value":
        # 数值走分桶通道，预训练语义在这里是噪声（见模块 docstring）
        if is_numeric_token(token):
            return None
        return value_surface(token)
    if channel == "type":
        return type_surface(token)
    raise ValueError(f"未知通道: {channel}")


# --------------------------------------------------------------------------
# 编码
# --------------------------------------------------------------------------

def _last_token_pool(
    hidden: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """last-token pooling（decoder-only 模型的官方句向量取法）。

    取每条序列**最后一个非 padding token** 的隐状态。

    实现要点：``padding_side`` 必须为 ``left``——只有左 padding 时，
    序列的最后一个位置总是真实 token，直接取 ``hidden[:, -1]`` 即可；
    否则要按 attention_mask 算出每条序列的最后一个有效位置。

    Args:
        hidden: ``[B, L, H]`` 的隐状态。
        attention_mask: ``[B, L]`` 的注意力掩码。

    Returns:
        ``[B, H]`` 的句向量。
    """
    if bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item()):
        # 全部左 padding：最后一个位置都是真实 token
        return hidden[:, -1]
    # 右 padding（或混合）：按掩码找最后一个有效位置
    seq_lengths = attention_mask.sum(dim=1) - 1
    idx = torch.arange(hidden.shape[0], device=hidden.device)
    return hidden[idx, seq_lengths]


def encode_texts(
    texts: Sequence[str],
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    device: Optional[torch.device] = None,
    batch_size: int = 64,
    max_length: int = 32,
    pooling: Optional[str] = None,
    normalize: bool = True,
    instruct: Optional[str] = None,
    dtype: str = "float32",
) -> np.ndarray:
    """用预训练模型把一组文本编码成向量。

    池化方式按模型自动选择（见 :data:`ENCODER_SPECS`）：

    - ``mean``：BERT 类（encoder-only）模型的默认；
    - ``cls``：取 ``[CLS]``；
    - ``last_token``：decoder-only 模型（Qwen3-Embedding）的官方取法，
      会自动把 tokenizer 的 ``padding_side`` 设成 ``left``。

    Args:
        texts: 待编码文本。
        model_name: HuggingFace 模型名或本地路径。
        device: 计算设备，默认自动选择 CUDA。
        batch_size: 批大小。
        max_length: 截断长度。RotoWire 的表面形式都很短，32 足够。
        pooling: 池化方式。``None`` = 按模型自动选择。
        normalize: 是否做 L2 归一化。
        instruct: 可选的任务指令。非 ``None`` 时每条文本前会加上
            ``Instruct: {instruct}\\nQuery: `` 前缀。本项目默认不用
            （对称相似度场景，指令会引入方向性偏置）。
        dtype: 模型加载精度。Qwen3-Embedding 原生 bf16。

    Returns:
        ``[len(texts), hidden_size]`` 的 float32 数组。
    """
    from transformers import AutoModel, AutoTokenizer

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spec = resolve_encoder_spec(model_name)
    if pooling is None:
        pooling = spec["pooling"]
    padding_side = spec["padding_side"]
    # last-token pooling 只有左 padding 才是对的
    if pooling == "last_token":
        padding_side = "left"

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side=padding_side)
    model = AutoModel.from_pretrained(model_name, dtype=getattr(torch, dtype))
    model.eval().to(device)

    if instruct:
        prefix = f"Instruct: {instruct}\nQuery: "
        texts = [prefix + t for t in texts]

    out_chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            chunk = list(texts[i: i + batch_size])
            enc = tokenizer(
                chunk, padding=True, truncation=True,
                max_length=max_length, return_tensors="pt",
            ).to(device)
            hidden = model(**enc).last_hidden_state        # [B, L, H]
            if pooling == "cls":
                vec = hidden[:, 0]
            elif pooling == "last_token":
                vec = _last_token_pool(hidden, enc["attention_mask"])
            else:
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            if normalize:
                vec = torch.nn.functional.normalize(vec, dim=-1)
            out_chunks.append(vec.float().cpu().numpy())

    model.cpu()
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not out_chunks:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(out_chunks, axis=0).astype(np.float32)


# --------------------------------------------------------------------------
# 投影
# --------------------------------------------------------------------------

def remove_common_direction(
    matrix: np.ndarray,
    n_remove: int = 1,
) -> np.ndarray:
    """去除向量集合里的**公共主方向**（"all-but-the-top" 后处理）。

    动机
    ----
    某些预训练模型（尤其是 **instruction-tuned 的检索模型**，如
    Qwen3-Embedding）的向量高度**各向异性**：所有向量都挤在一个狭窄的
    锥形区域里，彼此余弦相似度普遍很高。

    实测 Qwen3-Embedding-0.6B 在 12 个 NBA 属性名上：

    ======================  ==========  ==========  ==============
    指标                     mpnet       Qwen3       说明
    ======================  ==========  ==========  ==============
    与平均方向的平均余弦       0.623       0.803      越接近 1 越各向异性
    相关对平均余弦             0.665       0.701
    无关对平均余弦             0.434       0.675      **Qwen3 几乎不区分**
    区分度（相关 - 无关）       **0.230**    0.026      Qwen3 差 9 倍
    ======================  ==========  ==========  ==============

    这些模型是按"把 query 和相关文档拉近"来训练的，这会**主动压缩**无关文本
    之间的距离。对本项目这种**对称的 token→token 语义比较**场景，这是致命的：
    PCA 之前信号已经被压扁，投影无法凭空恢复。

    做法
    ----
    先求出所有向量的平均方向 ``mu``，再把 ``mu`` 从每个向量里减掉
    （等价于 PCA 的第 0 成分）。这能把向量在球面上"摊开"，恢复被公共方向
    压扁的相对差异。

    注意
    ----
    减完之后向量的**整体尺度会变小**（因为减掉了一个大分量），但 :func:`_whiten`
    最后会把整体 std 缩放回 1.0，所以不影响初始化的量级对齐。

    Args:
        matrix: ``[N, H]`` 的向量集合。
        n_remove: 要去除的公共主方向个数（默认 1）。

    Returns:
        ``[N, H]`` 的去公共方向后的向量。
    """
    if matrix.size == 0 or n_remove <= 0:
        return matrix

    centered = matrix.copy()
    for _ in range(n_remove):
        mu = centered.mean(axis=0, keepdims=True)
        norm = float(np.linalg.norm(mu))
        if norm < 1e-8:
            break
        mu = mu / norm
        # 去掉 mu 方向上的投影
        centered = centered - (centered @ mu.T) @ mu
    return centered


def pca_project(
    matrix: np.ndarray,
    out_dim: int,
    seed: int = 42,
    whiten_alpha: float = 0.0,
    n_remove_common: int = 0,
) -> np.ndarray:
    """把 ``[N, H]`` 投影到 ``[N, out_dim]``，优先用 PCA。

    PCA 保留预训练空间里方差最大的方向；随机投影会白白丢掉信息。

    样本数不足时的处理
    ------------------
    PCA 最多只能给出 ``min(N-1, H)`` 个非退化成分。当 ``N`` 远小于
    ``out_dim``（本项目的 attr 通道只有 61 个 token、type 通道只有 22 个），
    剩下的维度没有真实信息可填。

    此时**不补随机维**——随机维在白化后会被拉成等方差纯噪声，稀释真实信号。
    改为把有效成分**等比复制**到 ``out_dim`` 维。复制保持余弦相似度不变。

    白化（可选，默认关闭）
    ----------------------
    ``whiten_alpha`` 控制是否逐维除以标准差。**默认 0（不白化）**，
    因为实测逐维白化会破坏语义关系——PCA 各维 std 相差可达 100 倍，
    逐维除以 std 会把承载语义差异的低方差维度放大 3~4 倍，实测 attr 通道
    ``REB``↔``OREB`` 的余弦相似度从 0.621 塌缩到 -0.017（所有相似度都变成
    同一个值）。详见 :func:`_whiten`。

    若将来启用白化，**必须先白化、再复制**：白化在有效成分空间内做，
    复制只是把等方差的信号平铺到 600 维，余弦相似度保持不变；反过来
    先复制再白化会因为复制把同一份信号重复多次而使相似度整体坍缩。

    去除公共主方向（可选）
    --------------------
    ``n_remove_common > 0`` 时，在 PCA 之前先用
    :func:`remove_common_direction` 去掉公共主方向。对**各向异性**的编码器
    （如 Qwen3-Embedding）这能恢复被压扁的相对差异；详见该函数的实测数据。

    Args:
        matrix: 输入向量（已 L2 归一化）。
        out_dim: 目标维度。
        seed: 随机种子（保留给未来的其他用途）。
        whiten_alpha: 白化强度，0 = 不白化，1 = 完全白化。
        n_remove_common: PCA 前去掉的公共主方向个数（0 = 不去）。

    Returns:
        ``[N, out_dim]`` 的 float32 数组。
    """
    n, h = matrix.shape
    if h == 0:
        return np.zeros((n, out_dim), dtype=np.float32)

    if n_remove_common > 0:
        matrix = remove_common_direction(matrix, n_remove_common)

    centered = matrix - matrix.mean(axis=0, keepdims=True)
    # full_matrices=False 只需要右奇异向量（成分）
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)

    k = min(out_dim, vt.shape[0], max(1, n - 1))
    components = vt[:k]
    # ---- 成分符号规范化（保证跨进程 / 跨 LAPACK 版本可复现）----
    # SVD 的奇异向量符号是**任意的**（同一个子空间，符号可以整体翻转），
    # 不同 LAPACK 版本 / 不同进程可能给出相反的符号。实测同一份数据在
    # 两次不同时间的构建里出现 `-2.039` vs `+2.039` 的逐维翻转。
    # 这在语义上无害（只是一个正交变换），但会**破坏配对实验的可复现性**：
    # "同一 seed 下 baseline 与 pretrained 唯一差在 embedding 初值"这个
    # 前提要求初值本身是确定的。
    # 做法：强制每个成分在其绝对值最大的那个分量上为正。
    # components 的形状是 [k, H]，每**行**是一个成分向量。
    lead = np.abs(components).argmax(axis=1)              # 每行最大分量的列下标
    signs = np.sign(components[np.arange(k), lead])       # 取该分量的符号
    signs[signs == 0] = 1.0
    components = components * signs[:, None]

    projected = centered @ components.T                   # [N, k]
    # ---- 1. 在有效成分空间内缩放（对齐 N(0,1) 的量级）----
    projected = _whiten(projected, alpha=whiten_alpha)

    # ---- 2. 再复制补齐到 out_dim（保持余弦相似度不变）----
    if k < out_dim:
        reps = int(np.ceil(out_dim / k))
        projected = np.tile(projected, (1, reps))[:, :out_dim]

    return projected.astype(np.float32)


def _whiten(matrix: np.ndarray, alpha: float = 1.0,
            target_std: float = 1.0) -> np.ndarray:
    """部分白化 + 整体缩放到目标标准差。

    **默认 ``alpha=0``（不白化）是有意为之**，理由是实测：

    PCA 主成分按方差降序排列，各维 std 相差可达 100 倍（attr 通道实测
    0.289 -> 0.003）。如果逐维除以 std，承载语义差异的**低方差维度**会被
    放大 3~4 倍，反而淹没高方差维度里的一致性信号——实测 attr 通道
    ``REB`` 与 ``OREB`` 的余弦相似度会从 **0.621 塌缩到 -0.017**（所有
    相似度都变成同一个值，语义关系完全丢失）。

    也就是说：语义保留比尺度均匀重要得多。尺度失衡由后续可训练的
    MLP / attention 层自行适应，而语义一旦被白化破坏就无法恢复。

    - ``alpha=0``（默认）：只做整体缩放，保留 PCA 的方差结构与语义关系。
    - ``alpha=1.0``：完全白化，各维等方差，最接近 ``N(0, 1)``，
      但**会破坏语义**（见上）。

    Args:
        matrix: ``[N, D]``。
        alpha: 白化强度。0 = 只整体缩放，1 = 每维等方差。
        target_std: 整体目标标准差（对齐 ``nn.Embedding`` 的 ``N(0, 1)``）。

    Returns:
        缩放后的矩阵。
    """
    if matrix.size == 0:
        return matrix

    if alpha > 0:
        std = matrix.std(axis=0, keepdims=True)             # [1, D]
        # 方差接近 0 的维度放大后是纯噪声，保持原样
        degenerate = std < 1e-4
        scale = np.where(degenerate, 1.0, np.power(np.maximum(std, 1e-8), alpha))
        scaled = matrix / scale
    else:
        scaled = matrix

    # 整体缩放到目标标准差
    g = float(scaled.std())
    if g > 1e-8:
        scaled = scaled * (target_std / g)
    return scaled


# --------------------------------------------------------------------------
# 组装初始化矩阵
# --------------------------------------------------------------------------

@dataclass
class PretrainedInit:
    """预训练初始化结果。

    Attributes:
        tables: ``{channel: [V, d_model]}`` 每个通道的初始化权重。
        masks: ``{channel: [V] bool}`` 该行是否由预训练向量提供。
            ``False`` 的行（数值、特殊 token）保持随机初始化。
        coverage: ``{channel: float}`` 被覆盖的 token 比例。
        meta: 复现所需的元信息（模型名、词表哈希等）。
    """

    tables: Dict[str, torch.Tensor] = field(default_factory=dict)
    masks: Dict[str, torch.Tensor] = field(default_factory=dict)
    coverage: Dict[str, float] = field(default_factory=dict)
    meta: Dict = field(default_factory=dict)


def build_pretrained_init(
    vocab_itos: Sequence[str],
    channel_tokens: Dict[str, Set[str]],
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    d_model: int = 600,
    device: Optional[torch.device] = None,
    seed: int = 42,
    pooling: Optional[str] = None,
    whiten_alpha: float = 0.0,
    instruct: Optional[str] = None,
    max_length: int = 32,
    dtype: str = "float32",
    n_remove_common: int = 0,
    projection: str = "pca",
) -> PretrainedInit:
    """为四个通道分别构造预训练初始化矩阵。

    projection='raw' 保留原始坐标，仅乘 sqrt(d_model) 对齐随机表的行范数；
    要求 d_model 等于编码器原维度，且不启用白化或公共方向去除。

    Args:
        vocab_itos: 词表（token 顺序即 embedding 行号）。
        channel_tokens: 各通道实际使用的 token 集合。
        model_name: 预训练模型名或本地路径。
        d_model: 目标维度。
        device: 计算设备。
        seed: PCA 补维的随机种子。
        pooling: 池化方式。``None`` = 按模型自动选择（见
            :data:`ENCODER_SPECS`）。
        whiten_alpha: 白化强度（0=不白化，1=完全白化）。
        instruct: 可选任务指令，默认 ``None``（对称相似度场景不加）。
        max_length: 编码时的最大长度。
        dtype: 模型加载精度。
        n_remove_common: PCA 前去掉的公共主方向个数（0 = 不去）。

    Returns:
        :class:`PretrainedInit`。
    """
    if projection not in ("pca", "raw"):
        raise ValueError(f"未知预训练投影方式: {projection}")
    if projection == "raw" and (whiten_alpha != 0 or n_remove_common != 0):
        raise ValueError("raw 模式不允许白化或去除公共方向")
    vocab_size = len(vocab_itos)
    stoi = {tok: i for i, tok in enumerate(vocab_itos)}

    # 池化方式：显式指定优先，否则按模型自动选
    spec = resolve_encoder_spec(model_name)
    eff_pooling = pooling if pooling is not None else spec["pooling"]

    # ---- 1. 收集每个通道要编码的 token 及其文本 ----
    per_channel_texts: Dict[str, List[Tuple[int, str]]] = {}
    for ch in CHANNELS:
        items: List[Tuple[int, str]] = []
        for tok in sorted(channel_tokens.get(ch, set())):
            idx = stoi.get(tok)
            if idx is None:
                continue
            text = channel_text(ch, tok)
            if text is None:
                continue
            items.append((idx, text))
        per_channel_texts[ch] = items

    # ---- 2. 统一编码（把四个通道的文本拼在一起，一次过模型）----
    flat: List[str] = []
    spans: Dict[str, Tuple[int, int]] = {}
    for ch in CHANNELS:
        start = len(flat)
        flat.extend(text for _idx, text in per_channel_texts[ch])
        spans[ch] = (start, len(flat))

    hidden = encode_texts(
        flat, model_name=model_name, device=device, pooling=eff_pooling,
        instruct=instruct, max_length=max_length, dtype=dtype,
    ) if flat else np.zeros((0, 0), dtype=np.float32)

    # ---- 3. PCA 投影（分通道）----
    # 四路 embedding 表的参数彼此独立（虽然共用词表 id），所以每个通道应
    # 有自己的语义坐标系。合并做 PCA 会让 token 数多的通道（entity 906、
    # value 1124）主导主成分，把 token 少的通道（attr 61、type 22）压扁。
    proj_by_channel: Dict[str, np.ndarray] = {}
    for ch in CHANNELS:
        s, e = spans[ch]
        if e > s:
            if projection == "raw":
                if hidden.shape[1] != d_model:
                    raise ValueError(
                        f"raw 模式要求 d_model={hidden.shape[1]}，实际为 {d_model}"
                    )
                # encode_texts 已做 L2 归一化。单一正标量保持坐标方向、
                # 余弦和相对距离，同时匹配 N(0,1) 表的典型行范数。
                proj_by_channel[ch] = hidden[s:e] * np.sqrt(d_model)
            else:
                proj_by_channel[ch] = pca_project(
                    hidden[s:e], d_model, seed=seed, whiten_alpha=whiten_alpha,
                    n_remove_common=n_remove_common,
                )
        else:
            proj_by_channel[ch] = np.zeros((0, d_model), dtype=np.float32)

    # ---- 4. 铺回各通道的 [V, d_model] 矩阵 ----
    tables: Dict[str, torch.Tensor] = {}
    masks: Dict[str, torch.Tensor] = {}
    coverage: Dict[str, float] = {}

    for ch in CHANNELS:
        mat = np.zeros((vocab_size, d_model), dtype=np.float32)
        mask = np.zeros(vocab_size, dtype=bool)
        items = per_channel_texts[ch]
        if items:
            proj = proj_by_channel[ch]
            rows = np.array([idx for idx, _ in items], dtype=np.int64)
            mat[rows] = proj
            mask[rows] = True
        tables[ch] = torch.from_numpy(mat)
        masks[ch] = torch.from_numpy(mask)
        coverage[ch] = float(mask.sum()) / max(1, vocab_size)

    meta = {
        "model_name": model_name,
        "d_model": d_model,
        "pooling": eff_pooling,
        "seed": seed,
        "whiten_alpha": whiten_alpha,
        "instruct": instruct,
        "max_length": max_length,
        "dtype": dtype,
        "n_remove_common": n_remove_common,
        "projection": projection,
        "raw_scale": float(np.sqrt(d_model)) if projection == "raw" else None,
        "hidden_size": int(hidden.shape[1]) if hidden.size else 0,
        "vocab_size": vocab_size,
        "vocab_sha256": vocab_hash(vocab_itos),
        "coverage": coverage,
    }
    return PretrainedInit(tables=tables, masks=masks, coverage=coverage, meta=meta)


def vocab_hash(vocab_itos: Sequence[str]) -> str:
    """词表内容的哈希，用于缓存有效性校验。"""
    h = hashlib.sha256()
    for tok in vocab_itos:
        h.update(tok.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


# --------------------------------------------------------------------------
# 缓存
# --------------------------------------------------------------------------

def save_cache(init: PretrainedInit, path: str) -> None:
    """把初始化矩阵存成 npz。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload: Dict[str, np.ndarray] = {}
    for ch in CHANNELS:
        payload[f"table_{ch}"] = init.tables[ch].numpy()
        payload[f"mask_{ch}"] = init.masks[ch].numpy()
    payload["meta"] = np.array(json.dumps(init.meta, ensure_ascii=False))
    np.savez_compressed(path, **payload)


def load_cache(
    path: str,
    vocab_itos: Sequence[str],
    d_model: int,
    model_name: Optional[str] = None,
    whiten_alpha: Optional[float] = None,
    pooling: Optional[str] = None,
    instruct: Optional[str] = None,
    n_remove_common: Optional[int] = None,
    projection: str = "pca",
) -> Optional[PretrainedInit]:
    """读取缓存；词表/维度/模型/池化/指令/白化参数不匹配时返回 ``None``。

    校验项（任意一项不符即失效并重建）：

    1. 词表 SHA-256
    2. ``d_model``
    3. 预训练模型名
    4. ``whiten_alpha``
    5. ``pooling``——池化方式错了句向量完全不同，必须失效
    6. ``instruct``——指令变了向量也变了
    7. ``n_remove_common``——公共主方向去除个数不同，投影结果也不同

    Args:
        path: npz 缓存路径。
        vocab_itos: 当前词表。
        d_model: 目标维度。
        model_name: 期望的预训练模型名。
        whiten_alpha: 期望的白化强度。
        pooling: 期望的池化方式（``None`` = 不校验）。
        instruct: 期望的指令（``None`` = 不校验）。

    Returns:
        :class:`PretrainedInit` 或 ``None``（缓存无效）。
    """
    if not os.path.exists(path):
        return None
    try:
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
    except Exception:
        return None

    if meta.get("projection", "pca") != projection:
        return None
    if meta.get("vocab_sha256") != vocab_hash(vocab_itos):
        return None
    if int(meta.get("d_model", -1)) != int(d_model):
        return None
    if model_name is not None and meta.get("model_name") != model_name:
        return None
    if whiten_alpha is not None:
        # 旧缓存没有该字段，或值不同，都算失效——必须重建
        cached_alpha = meta.get("whiten_alpha")
        if cached_alpha is None or abs(float(cached_alpha) - float(whiten_alpha)) > 1e-9:
            return None
    if pooling is not None:
        # 池化方式决定句向量本身，必须严格匹配
        if meta.get("pooling") != pooling:
            return None
    if instruct is not None:
        # 指令变了向量也变了
        if (meta.get("instruct") or None) != (instruct or None):
            return None
    if n_remove_common is not None:
        # 缺字段视为 0（旧缓存兼容），但值不同必须失效
        cached_nrc = meta.get("n_remove_common", 0)
        if int(cached_nrc) != int(n_remove_common):
            return None

    tables = {ch: torch.from_numpy(data[f"table_{ch}"]) for ch in CHANNELS}
    masks = {ch: torch.from_numpy(data[f"mask_{ch}"]) for ch in CHANNELS}
    return PretrainedInit(
        tables=tables, masks=masks,
        coverage=meta.get("coverage", {}), meta=meta,
    )


def load_or_build_init(
    vocab_itos: Sequence[str],
    channel_tokens: Dict[str, Set[str]],
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
    d_model: int = 600,
    cache_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    seed: int = 42,
    pooling: Optional[str] = None,
    rebuild: bool = False,
    whiten_alpha: float = 0.0,
    instruct: Optional[str] = None,
    max_length: int = 32,
    dtype: str = "float32",
    n_remove_common: int = 0,
    projection: str = "pca",
) -> PretrainedInit:
    """优先读缓存，缓存无效时重新编码并写回。

    Args:
        vocab_itos: 词表。
        channel_tokens: 各通道使用的 token 集合。
        model_name: 预训练模型名或本地路径。
        d_model: 目标维度。
        cache_path: npz 缓存路径。
        device: 计算设备。
        seed: 随机种子。
        pooling: 池化方式（``None`` = 按模型自动选）。
        rebuild: 强制重建缓存。
        whiten_alpha: 白化强度。
        instruct: 可选任务指令。
        max_length: 编码最大长度。
        dtype: 模型加载精度。
        n_remove_common: PCA 前去掉的公共主方向个数。

    Returns:
        :class:`PretrainedInit`。
    """
    eff_pooling = pooling if pooling is not None else resolve_encoder_spec(model_name)["pooling"]
    if cache_path and not rebuild:
        cached = load_cache(
            cache_path, vocab_itos, d_model, model_name,
            whiten_alpha=whiten_alpha, pooling=eff_pooling, instruct=instruct,
            n_remove_common=n_remove_common, projection=projection,
        )
        if cached is not None:
            return cached

    init = build_pretrained_init(
        vocab_itos, channel_tokens,
        model_name=model_name, d_model=d_model,
        device=device, seed=seed, pooling=eff_pooling,
        whiten_alpha=whiten_alpha, instruct=instruct,
        max_length=max_length, dtype=dtype,
        n_remove_common=n_remove_common, projection=projection,
    )
    if cache_path:
        save_cache(init, cache_path)
    return init
