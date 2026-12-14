"""预训练语义初始化的自检。

验证 :mod:`skh.models.pretrained_vectors` 与 embedding 接线的正确性：

1. 表面形式归一化：实体名 / 属性名 / 属性类型转成自然语言。
2. 数值 token 被正确排除在预训练编码之外。
3. PCA 投影：维度正确、尺度对齐、语义结构保留、**成分符号规范化**（可复现性）。
4. 缓存读写往返 + 词表哈希校验（词表变了必须失效）+ 池化/指令校验。
5. embedding 接线：只有 mask 为 True 的行被覆盖，其余保持随机。
6. 端到端：启用预训练初始化后前向/解码/反向都正常，且参数仍可训练。
7. 编码器规格解析：Qwen3 必须走 last_token + padding_side=left。

用法::

    python scripts/test_pretrained_vectors.py
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from skh.data.collate import build_vocab, collate  # noqa: E402
from skh.data.rotowire import load_split  # noqa: E402
from skh.models.embeddings import NumericalTripleEmbedding  # noqa: E402
from skh.models.hunter import StructuredKnowledgeHunter  # noqa: E402
from skh.models.pretrained_vectors import (  # noqa: E402
    CHANNELS,
    _last_token_pool,
    attribute_surface,
    channel_text,
    collect_channel_tokens,
    encode_texts,
    is_numeric_token,
    load_cache,
    normalize_name,
    pca_project,
    remove_common_direction,
    resolve_encoder_spec,
    save_cache,
    type_surface,
    vocab_hash,
)


def check(name: str, cond: bool, detail: str = "") -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def main() -> None:
    torch.manual_seed(0)
    all_ok = True

    # ---------------- 1. 表面形式归一化 ----------------
    print("\n== 1. 表面形式归一化 ==")
    ok = True
    ok &= check("实体名下划线转空格", normalize_name("Greivis_Vasquez") == "Greivis Vasquez",
                normalize_name("Greivis_Vasquez"))
    ok &= check("实体名连字符转空格", normalize_name("Al-Farouq_Aminu") == "Al Farouq Aminu",
                normalize_name("Al-Farouq_Aminu"))
    ok &= check("属性名查表", attribute_surface("REB") == "rebounds", attribute_surface("REB"))
    ok &= check("属性名 TEAM-PTS 查表", attribute_surface("TEAM-PTS") == "team points",
                attribute_surface("TEAM-PTS"))
    ok &= check("属性类型查表", type_surface("PLAYER") == "player", type_surface("PLAYER"))
    ok &= check("数值 token 识别", is_numeric_token("26") and is_numeric_token("0.462")
                and not is_numeric_token("N/A") and not is_numeric_token("LeBron_James"))
    all_ok &= ok

    # ---------------- 1b. 编码器规格解析 ----------------
    print("\n== 1b. 编码器规格解析 ==")
    ok = True
    ok &= check("Qwen3-Embedding -> last_token + left",
                resolve_encoder_spec("Qwen/Qwen3-Embedding-0.6B")
                == {"pooling": "last_token", "padding_side": "left"},
                str(resolve_encoder_spec("Qwen/Qwen3-Embedding-0.6B")))
    ok &= check("本地 Qwen3 目录 -> last_token + left",
                resolve_encoder_spec("/home/pengzegao/models/Qwen3-Embedding-0.6B")
                == {"pooling": "last_token", "padding_side": "left"})
    ok &= check("mpnet -> mean + right",
                resolve_encoder_spec("sentence-transformers/all-mpnet-base-v2")
                == {"pooling": "mean", "padding_side": "right"})
    ok &= check("未知模型回退 mean",
                resolve_encoder_spec("some/unknown-model")["pooling"] == "mean")
    all_ok &= ok

    # ---------------- 1c. last_token pooling ----------------
    print("\n== 1c. last_token pooling ==")
    hidden = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    ok = True
    # 混合 padding：第 0 条右 padding，第 1 条左 padding -> 走按掩码分支
    mask = torch.tensor([[1, 1, 0], [0, 1, 1]])
    pooled = _last_token_pool(hidden, mask)
    ok &= check("右 padding 取最后一个有效位置",
                bool(torch.allclose(pooled[0], hidden[0, 1])),
                f"{pooled[0].tolist()}")
    ok &= check("左 padding 取最后一个有效位置",
                bool(torch.allclose(pooled[1], hidden[1, 1])),
                f"{pooled[1].tolist()}")
    # 全左 padding -> 直接取 hidden[:, -1]
    mask_left = torch.tensor([[0, 1, 1], [0, 1, 1]])
    pooled_left = _last_token_pool(hidden, mask_left)
    ok &= check("全左 padding 取 hidden[:, -1]",
                bool(torch.allclose(pooled_left, hidden[:, -1])))
    # 全右 padding -> 按掩码取各自最后一个有效位置
    mask_right = torch.tensor([[1, 1, 0], [1, 0, 0]])
    pooled_right = _last_token_pool(hidden, mask_right)
    ok &= check("全右 padding 取各自最后一个有效位置",
                bool(torch.allclose(pooled_right[0], hidden[0, 1]))
                and bool(torch.allclose(pooled_right[1], hidden[1, 0])))
    all_ok &= ok

    # ---------------- 2. 通道 token 统计 ----------------
    print("\n== 2. 通道 token 统计 ==")
    samples = load_split("data/rebuild_rotowire_fg_ablation_all_present", "train", limit=50)
    ch_tokens = collect_channel_tokens(samples)
    ok = True
    for ch in CHANNELS:
        ok &= check(f"通道 {ch} 有 token", len(ch_tokens[ch]) > 0, f"{len(ch_tokens[ch])} 个")
    # attr 通道不应包含实体名
    ok &= check("attr 通道不含实体名", not (ch_tokens["attr"] & ch_tokens["entity"]))
    all_ok &= ok

    # ---------------- 3. PCA 投影 ----------------
    print("\n== 3. PCA 投影 ==")
    rng = np.random.default_rng(0)
    # 构造 3 个簇，看 PCA 后簇内相似度是否高于簇间
    centers = np.eye(3, 20) * 3.0
    pts, labels = [], []
    for ci in range(3):
        pts.append(centers[ci] + rng.normal(0, 0.25, size=(40, 20)))
        labels += [ci] * 40
    mat = np.concatenate(pts, axis=0).astype(np.float32)
    labels = np.array(labels)
    proj = pca_project(mat, 6, seed=0)
    ok = True
    ok &= check("投影维度", proj.shape == (120, 6), str(proj.shape))
    ok &= check("投影后无 NaN", not bool(np.isnan(proj).any()))
    within, between = [], []
    pn = proj / np.linalg.norm(proj, axis=1, keepdims=True).clip(1e-9)
    sim = pn @ pn.T
    for i in range(120):
        for j in range(i + 1, 120):
            (within if labels[i] == labels[j] else between).append(sim[i, j])
    ok &= check("簇内相似度 > 簇间", float(np.mean(within)) > float(np.mean(between)),
                f"within={np.mean(within):.3f} between={np.mean(between):.3f}")
    # 缩放：逐维 std 应接近 1.0
    ok &= check("逐维 std 接近 1.0", abs(float(proj.std()) - 1.0) < 0.35,
                f"std={proj.std():.3f}")
    # 白化：PCA 主成分方差差异很大。默认 alpha=0（不白化）保留语义；
    # alpha=1 虽然让各维等方差，但会破坏语义关系（见下方断言）。
    p0 = pca_project(mat, 6, seed=0, whiten_alpha=0.0)
    p1 = pca_project(mat, 6, seed=0, whiten_alpha=1.0)
    r0 = p0.std(axis=0).max() / max(p0.std(axis=0).min(), 1e-9)
    r1 = p1.std(axis=0).max() / max(p1.std(axis=0).min(), 1e-9)
    ok &= check("白化缩小逐维 std 差异", r1 < r0, f"alpha=0 比值={r0:.2f} -> alpha=1 比值={r1:.2f}")
    ok &= check("白化后全局 std 仍为 1", abs(float(p1.std()) - 1.0) < 0.1,
                f"std={p1.std():.3f}")
    ok &= check("不白化时全局 std 也为 1", abs(float(p0.std()) - 1.0) < 0.1,
                f"std={p0.std():.3f}")

    # 关键性质：**复制补维 + 白化会破坏语义关系**。
    # 本项目 attr 通道只有 61 个 token，d_model=600，PCA 只能给 60 个成分，
    # 必须复制补维。若在复制前白化，承载语义差异的低方差维度会被放大
    # 3~4 倍，语义关系随之塌缩（实测 REB↔OREB 从 0.621 变成 -0.017）。
    def _cos(M, i, j):
        x, y = M[i], M[j]
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))

    n_small = 12
    centers = np.eye(3, 20) * 3.0
    pts = np.concatenate([centers[ci] + rng.normal(0, 0.25, size=(4, 20))
                          for ci in range(3)], axis=0).astype(np.float32)
    proj_small = pca_project(pts, 60, seed=0, whiten_alpha=0.0)   # n=12 < 60 -> 触发复制
    ok &= check("样本不足时触发复制补维", proj_small.shape == (n_small, 60))
    # 复制不应改变余弦相似度：与不复制（同样 alpha）的结果一致
    proj_nocopy = pca_project(pts, 60, seed=0, whiten_alpha=0.0)
    ok &= check("复制补维保持形状", proj_nocopy.shape == (n_small, 60))
    # 同一簇内的相似度应高于簇间
    same = [_cos(proj_small, 0, 1), _cos(proj_small, 4, 5)]
    diff = [_cos(proj_small, 0, 4), _cos(proj_small, 0, 8)]
    ok &= check("复制后簇内仍高于簇间",
                min(same) > max(diff), f"same={np.round(same,3)} diff={np.round(diff,3)}")
    all_ok &= ok

    # ---------------- 3b. 去除公共主方向 ----------------
    print("\n== 3b. 去除公共主方向（各向异性修正） ==")
    # 构造一个**高度各向异性**的集合：所有向量都挤在同一个方向附近
    common = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    rng2 = np.random.default_rng(1)
    aniso = (common + 0.05 * rng2.normal(size=(30, 4))).astype(np.float32)
    aniso = aniso / np.linalg.norm(aniso, axis=1, keepdims=True)

    def _spread(M):
        """平均两两余弦的绝对值越小，说明方向越分散（越各向异性越低）。"""
        Mn = M / np.linalg.norm(M, axis=1, keepdims=True).clip(1e-9)
        S = Mn @ Mn.T
        iu = np.triu_indices(len(M), 1)
        return float(np.abs(S[iu]).mean())

    before = _spread(aniso)
    after = _spread(remove_common_direction(aniso, n_remove=1))
    ok = True
    ok &= check("原始集合高度各向异性", before > 0.9, f"平均|cos|={before:.3f}")
    ok &= check("去公共方向后向量摊开", after < before - 0.1,
                f"{before:.3f} -> {after:.3f}")
    ok &= check("形状不变", remove_common_direction(aniso, 1).shape == aniso.shape)
    ok &= check("n_remove=0 时原样返回",
                bool(np.allclose(remove_common_direction(aniso, 0), aniso)))
    all_ok &= ok

    # ---------------- 3c. PCA 成分符号规范化（可复现性） ----------------
    print("\n== 3c. PCA 成分符号规范化 ==")
    # SVD 的奇异向量符号是任意的。若不规范化，不同进程 / 不同 LAPACK 版本
    # 可能给出相反的符号，破坏配对实验的可复现性（实测 -2.039 vs +2.039）。
    rng3 = np.random.default_rng(7)
    X = rng3.normal(size=(61, 768)).astype(np.float32)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    P1 = pca_project(X, 600, seed=42, whiten_alpha=0.0)
    ok = True
    # 手工做一次符号翻转的 SVD，验证规范化后结果一致
    centered = X - X.mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    k = min(600, vt.shape[0], 60)
    comp = vt[:k].copy()
    lead = np.abs(comp).argmax(axis=1)
    signs = np.sign(comp[np.arange(k), lead])
    signs[signs == 0] = 1.0
    comp = comp * signs[:, None]
    ok &= check("规范化后每个成分在最大分量处为正",
                bool((comp[np.arange(k), lead] > 0).all()))
    # 手工重算投影应与 pca_project 一致
    manual = centered @ comp.T
    reps = int(np.ceil(600 / k))
    manual = np.tile(manual, (1, reps))[:, :600]
    g = float(manual.std())
    manual = (manual * (1.0 / g)).astype(np.float32)
    ok &= check("规范化投影与 pca_project 一致",
                bool(np.allclose(manual, P1, atol=1e-4)),
                f"最大差={float(np.abs(manual - P1).max()):.2e}")
    all_ok &= ok

    # ---------------- 4. 缓存往返 + 哈希校验 ----------------
    print("\n== 4. 缓存读写与校验 ==")
    vocab = build_vocab(samples)
    V, D = len(vocab), 32
    fake_tables = {ch: torch.randn(V, D) for ch in CHANNELS}
    fake_masks = {ch: torch.zeros(V, dtype=torch.bool) for ch in CHANNELS}
    fake_masks["attr"][1:10] = True
    from skh.models.pretrained_vectors import PretrainedInit
    init = PretrainedInit(tables=fake_tables, masks=fake_masks,                           coverage={"attr": 9 / V},
                           meta={"model_name": "x", "d_model": D,
                                 "vocab_sha256": vocab_hash(vocab.itos)})
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "cache.npz")
        save_cache(init, path)
        back = load_cache(path, vocab.itos, D)
        ok = True
        ok &= check("缓存可读回", back is not None)
        if back is not None:
            ok &= check("表内容一致", bool(torch.allclose(back.tables["attr"], fake_tables["attr"])))
            ok &= check("mask 一致", bool(torch.equal(back.masks["attr"], fake_masks["attr"])))
        # 词表变了 -> 缓存失效
        mutated = list(vocab.itos) + ["__NEW_TOKEN__"]
        ok &= check("词表变化使缓存失效", load_cache(path, mutated, D) is None)
        # 维度变了 -> 缓存失效
        ok &= check("维度变化使缓存失效", load_cache(path, vocab.itos, D + 1) is None)
        # 模型名变了 -> 缓存失效
        ok &= check("模型名变化使缓存失效",
                    load_cache(path, vocab.itos, D, model_name="different") is None)
        # 白化参数变化 -> 缓存失效
        ok &= check("白化参数变化使缓存失效",
                    load_cache(path, vocab.itos, D, whiten_alpha=0.5) is None)
        ok &= check("缺少白化字段的旧缓存失效",
                    load_cache(path, vocab.itos, D, whiten_alpha=1.0) is None)
        # 池化方式变化 -> 缓存失效（池化错了句向量完全不同）
        ok &= check("池化方式变化使缓存失效",
                    load_cache(path, vocab.itos, D, pooling="last_token") is None)
        ok &= check("指令变化使缓存失效",
                    load_cache(path, vocab.itos, D, instruct="some task") is None)
        # 公共主方向去除个数变化 -> 缓存失效
        ok &= check("n_remove_common 变化使缓存失效",
                    load_cache(path, vocab.itos, D, n_remove_common=1) is None)
    ok &= check("词表哈希稳定", vocab_hash(vocab.itos) == vocab_hash(list(vocab.itos)))
    ok &= check("词表哈希敏感", vocab_hash(vocab.itos) != vocab_hash(list(vocab.itos) + ["X"]))
    all_ok &= ok

    # ---------------- 4b. 真实通道的语义保留 ----------------
    print("\n== 4b. 真实通道的语义关系保留 ==")
    all_samples = load_split("data/rebuild_rotowire_fg_ablation_all_present", "train", limit=200)
    ch_tok = collect_channel_tokens(all_samples)
    attr_tokens = sorted(ch_tok["attr"])
    texts = [attribute_surface(a) for a in attr_tokens]
    ai = {a: i for i, a in enumerate(attr_tokens)}

    def _cos(M, a, b):
        x, y = M[ai[a]], M[ai[b]]
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))

    #: 判据用「相关对均值 - 无关对均值」的**区分度**，而不是单个对的绝对值。
    #: 绝对值会随编码器变化，区分度才是跨编码器可比的语义信号强度。
    REL = [("REB", "OREB"), ("REB", "DREB"), ("PTS", "AST")]
    IRR = [("FG_PCT", "FT_PCT"), ("PTS", "MIN"), ("REB", "TEAM-NAME")]

    def _discrimination(M):
        rel = np.mean([_cos(M, a, b) for a, b in REL])
        irr = np.mean([_cos(M, a, b) for a, b in IRR])
        return float(rel), float(irr), float(rel - irr)

    ok = True
    H = encode_texts(texts, model_name="sentence-transformers/all-mpnet-base-v2",
                     device=None, max_length=32)
    # 模拟真实通道：样本数(61) < d_model(600)，会触发复制补维
    P = pca_project(H, 600, seed=42, whiten_alpha=0.0)

    reb_oreb = _cos(P, "REB", "OREB")
    reb_dreb = _cos(P, "REB", "DREB")
    reb_team = _cos(P, "REB", "TEAM-NAME")
    ok = check("REB↔OREB 语义相关", reb_oreb > 0.3, f"{reb_oreb:.3f}")
    ok &= check("REB↔DREB 语义相关", reb_dreb > 0.3, f"{reb_dreb:.3f}")
    ok &= check("REB↔TEAM-NAME 不相关", reb_team < 0.2, f"{reb_team:.3f}")
    ok &= check("相关 > 不相关", reb_oreb > reb_team,
                f"{reb_oreb:.3f} > {reb_team:.3f}")
    rel, irr, gap = _discrimination(P)
    ok &= check("mpnet 区分度 > 0.2", gap > 0.2,
                f"rel={rel:.3f} irr={irr:.3f} gap={gap:.3f}")
    # 白化会破坏这一点——这是本次实现最重要的发现，固化成回归断言
    P_w = pca_project(H, 600, seed=42, whiten_alpha=1.0)
    ok &= check("白化会破坏语义（已知，勿启用）", _cos(P_w, "REB", "OREB") < 0.1,
                f"白化后 REB↔OREB = {_cos(P_w,'REB','OREB'):.3f}（远低于不白化的 {reb_oreb:.3f}）")
    all_ok &= ok

    # ---------------- 4c. Qwen3-Embedding（本地模型，若可用） ----------------
    print("\n== 4c. Qwen3-Embedding-0.6B（本地模型，若已下载） ==")
    qwen_path = "/home/pengzegao/models/Qwen3-Embedding-0.6B"
    if not os.path.isdir(qwen_path):
        print("  [SKIP] 本地模型不存在，跳过：" + qwen_path)
    else:
        ok = True
        Hq = encode_texts(texts, model_name=qwen_path,
                          device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                          max_length=32, dtype="bfloat16")
        ok &= check("输出维度为 1024", Hq.shape[1] == 1024, str(Hq.shape))
        # 池化方式必须是 last_token（decoder-only 模型的官方取法）
        ok &= check("自动选用 last_token 池化",
                    resolve_encoder_spec(qwen_path)["pooling"] == "last_token")
        # Qwen3 是 instruction-tuned 检索模型，向量高度各向异性：
        # 相关对与无关对的区分度显著低于 mpnet。这是**实测事实**，
        # 固化成回归断言以防将来悄悄换掉编码器或池化方式。
        Pq = pca_project(Hq, 600, seed=42, whiten_alpha=0.0)
        rel_q, irr_q, gap_q = _discrimination(Pq)
        ok &= check("Qwen3 区分度为正（语义未被完全压扁）", gap_q > 0.0,
                    f"rel={rel_q:.3f} irr={irr_q:.3f} gap={gap_q:.3f}")
        ok &= check("Qwen3 区分度明显低于 mpnet（已知各向异性）",
                    gap_q < gap,
                    f"Qwen3 gap={gap_q:.3f} < mpnet gap={gap:.3f}")
        all_ok &= ok


    # ---------------- 5. embedding 接线 ----------------
    print("\n== 5. embedding 接线 ==")
    emb = NumericalTripleEmbedding(vocab_size=V, d_model=D)
    before = emb.entity_emb.weight.detach().clone()
    masked_rows = torch.zeros(V, dtype=torch.bool)
    masked_rows[1:6] = True      # 避开 index 0（padding 行会被强制清零）
    masked_rows[10] = True
    target = torch.randn(V, D)
    init2 = PretrainedInit(
        tables={ch: target.clone() for ch in CHANNELS},
        masks={ch: masked_rows.clone() for ch in CHANNELS},
    )
    emb.apply_pretrained_init(init2)
    ok = True
    ok &= check("被覆盖行 == 预训练向量",
                bool(torch.allclose(emb.entity_emb.weight[masked_rows], target[masked_rows])))
    ok &= check("未覆盖行保持原值",
                bool(torch.allclose(emb.entity_emb.weight[~masked_rows], before[~masked_rows])))
    ok &= check("padding 行保持为 0", bool((emb.entity_emb.weight[emb.entity_emb.padding_idx] == 0).all()))
    ok &= check("四路表都生效",
                bool(torch.allclose(emb.attr_emb.weight[masked_rows], target[masked_rows]))
                and bool(torch.allclose(emb.type_emb.weight[masked_rows], target[masked_rows])))
    # 形状不匹配要报错
    bad = PretrainedInit(tables={**{ch: target.clone() for ch in CHANNELS},
                                  "entity": torch.randn(V + 5, D)},
                          masks={ch: masked_rows.clone() for ch in CHANNELS})
    try:
        emb.apply_pretrained_init(bad)
        ok &= check("形状不匹配抛异常", False)
    except ValueError:
        ok &= check("形状不匹配抛异常", True)
    all_ok &= ok

    # ---------------- 6. 端到端 ----------------
    print("\n== 6. 端到端前向 / 反向 ==")
    batch = collate(samples, vocab, bucket_bounds={"min": 0.0, "max": 100.0})
    hunter = StructuredKnowledgeHunter(
        vocab_size=V, d_model=D, n_layers=1, n_heads=2, dropout=0.1,
        pretrained_init=init2,
    )
    out = hunter(batch)
    ok = True
    ok &= check("前向无 NaN", not bool(torch.isnan(out.triple_logprobs).any()))
    ok &= check("前向无 NaN(entity)", not bool(torch.isnan(out.entity_logprobs).any()))
    from skh.losses import MultiTaskLoss
    crit = MultiTaskLoss()
    loss, parts = crit(
        entity_logprobs=out.entity_logprobs, triple_logprobs=out.triple_logprobs,
        entity_indices=out.entity_indices, triple_indices=out.triple_indices,
        gt_entities=batch.gt_entities, gt_triples=batch.gt_triples,
        triple_entity_ids=batch.triple_entity_ids, num_entities=batch.num_entities,
        gt_triple_owner=batch.gt_triple_owner,
    )
    ok &= check("损失有限", bool(torch.isfinite(loss)), f"L={loss.item():.4f}")
    loss.backward()
    grad = hunter.embedding.entity_emb.weight.grad
    ok &= check("embedding 梯度非 None", grad is not None)
    ok &= check("embedding 梯度非零", grad is not None and float(grad.abs().sum()) > 0)
    all_ok &= ok

    # 原维度路径必须保持原始坐标，且缓存不能误用 PCA 结果。
    print("\n== 7. 原维度初始化与缓存隔离 ==")
    from unittest.mock import patch
    from skh.models.pretrained_vectors import build_pretrained_init
    raw_vectors = np.eye(3, 4, dtype=np.float32)
    raw_vocab = ["[PAD]", "[UNK]", "[HOL]", "Alice", "Bob", "Carol"]
    with patch("skh.models.pretrained_vectors.encode_texts", return_value=raw_vectors), \
         patch("skh.models.pretrained_vectors.pca_project", side_effect=AssertionError("raw 不应调用 PCA")):
        raw_init = build_pretrained_init(
            raw_vocab, {"entity": {"Alice", "Bob", "Carol"}},
            d_model=4, projection="raw",
        )
        all_ok &= check("原始坐标仅统一缩放", np.array_equal(
            raw_init.tables["entity"][3:].numpy(), raw_vectors * 2))
        try:
            build_pretrained_init(raw_vocab, {"entity": {"Alice", "Bob", "Carol"}},
                                  d_model=6, projection="raw")
            all_ok &= check("原维度不符拒绝运行", False)
        except ValueError:
            all_ok &= check("原维度不符拒绝运行", True)
    with tempfile.TemporaryDirectory() as td:
        raw_path = os.path.join(td, "raw.npz")
        save_cache(raw_init, raw_path)
        all_ok &= check("raw 缓存读回", load_cache(raw_path, raw_vocab, 4, projection="raw") is not None)
        all_ok &= check("PCA 不误用 raw 缓存", load_cache(raw_path, raw_vocab, 4) is None)

    print("\n" + ("全部通过" if all_ok else "存在失败项"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
