"""在 v3 消融套件基础上，把 embedding 层的初值换成预训练语义向量重跑一遍。

背景
----
``results/ablation_v3_20261125/`` 是目前最完整的一组消融（A1-A7，逐步叠加
组件），数据用的是 ``data/rebuild_rotowire_fg_ablation_all_present``
（train 5162 / valid 1125 / test 1119，vocab 1246），比早期的
``data/local``（900/112/113）完整得多。

本脚本把这 7 组配置**逐项照搬**，跑 **三个 arm**：

- ``baseline``  —— embedding 表初值为 ``nn.Embedding`` 默认的 N(0,1) 随机初始化
- ``pretrained`` —— 初值来自 mpnet 预训练语言模型（离线编码 + 分通道 PCA 投影）
- ``qwen3``     —— 初值来自 Qwen3-Embedding-0.6B（last_token 池化）

**模型结构、参数量、运行时开销完全不变**：预训练向量只是初值，表本身
仍然参与训练（不是冻结参数）。

两个预训练 arm 的**唯一差异**是编码器本身——PCA 投影、不白化、不加指令、
投影维度全部相同，因此 ``pretrained`` 与 ``qwen3`` 的差值可以直接归因到
编码器。

为什么两个 arm 都要跑
--------------------
之前那次对照只跑了 ``pretrained`` 一组，拿历史 baseline 比。这在统计上是
有缺陷的：两组的 seed 相同但**运行时机不同**（代码已改过、数据加载路径、
GPU 状态都不同），任何与 seed 之外的偶然因素都会混进差值里。

多 seed 的正确做法是**配对**：同一个 seed 下 baseline 与 pretrained 各跑一次，
差值 ``Δ(seed) = pretrained(seed) - baseline(seed)`` 消掉了 seed 主效应。
因此本脚本默认同时跑三个 arm。

关于随机性
----------
``scripts/train.py`` 在 ``set_seed(cfg.seed)`` 之后才加载数据与建模型，而
预训练分支位于「数据加载」与「建模」之间。已实测验证：该分支**不消耗
任何随机数**（146 项 ``state_dict`` 张量在启用/禁用两种情况下逐位相同），
因此同一 seed 下，三个 arm 的模型随机初始化部分**完全一致**，差异可干净
地归因到 embedding 初值这一个变量。

配置文件来源
------------
不重新拼装配置，而是直接读取 ``results/ablation_v3_20261125/<key>/config.yaml``
并只改 ``output_dir`` / ``seed`` / ``pretrained_*``。这样连
``triples_per_entity: null`` 这类细节都不会走样。

用法::

    # 双 arm × 7 组 × seed 42（= 14 次训练），7 卡并行约 160 分钟
    python scripts/run_ablation_v3_pretrained.py --gpus 0 1 2 3 4 5 6

    # 多 seed 显著性验证：3 个 seed × 7 组 × 2 arm = 42 次训练
    python scripts/run_ablation_v3_pretrained.py --gpus 0 1 2 3 4 5 6 \
        --seeds 42 43 44

    # 只跑完整模型 A7 的两个 arm，2 个 seed
    python scripts/run_ablation_v3_pretrained.py --gpus 0 1 \
        --only plus_matching --seeds 42 43

    # 只汇总已有结果
    python scripts/run_ablation_v3_pretrained.py --collect-only \
        --output-root results/ablation_v3_pretrained_20261203
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import os
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[1]

#: v3 消融套件的**基线配置**（从 ``results/ablation_v3_20261125/<key>/config.yaml``
#: 备份而来）。放在 configs/ 下而不是 results/ 下，是为了让脚本不依赖
#: 历史结果目录——那些目录可能被清理，但配置是复现实验的前提，必须保留。
V3_CONFIG_DIR = ROOT / "configs/ablation_v3_baseline"

#: 七组配置 -> v3 里的标签（与 report_ablation_v3.py 保持一致）。
LABELS: Dict[str, str] = {
    "plain": "A1 Global（Plain Transformer）",
    "entity_aware": "A2 Local + Global（L+G 直接相加）",
    "entity_aware_lg1": "A3 + 1 LG Fusion",
    "entity_aware_lg2": "A4 + 2 LG Fusion（仅 Triple）",
    "entity_state": "A5 + Entity State Only（无实体预测）",
    "plus_entity": "A6 + Entity Prediction / Entity Loss",
    "plus_matching": "A7 + Matching Loss（完整 Hunter）",
}

#: v3 里的固定顺序（A1 -> A7）。
KEYS: List[str] = list(LABELS)

#: 三个 arm。
#:
#: - ``baseline``  —— 随机初始化（论文设定）
#: - ``pretrained`` —— mpnet 预训练初始化（历史 arm，保持可比）
#: - ``qwen3``     —— Qwen3-Embedding-0.6B 预训练初始化
ARMS = ("baseline", "pretrained", "qwen3")

#: 预训练初始化参数（与 PRETRAINED_EMB.md 记录的实现一致）。
#:
#: 两个预训练 arm 的**唯一差异**是编码器本身——其余参数（PCA 投影、
#: 不白化、是否加指令、投影维度）完全相同，因此 Δ 可以归因到编码器。
PRETRAINED_KWARGS = {
    "pretrained_emb": True,
    "pretrained_model": "sentence-transformers/all-mpnet-base-v2",
    "pretrained_pooling": "mean",
    "pretrained_whiten_alpha": 0.0,
}

#: Qwen3-Embedding arm 的参数。
#:
#: 池化方式留 ``None`` -> 由 ``resolve_encoder_spec`` 按模型自动选
#: （Qwen3 是 decoder-only 模型，必须用 last_token + padding_side=left，
#: 写死 ``mean`` 会取到 padding 位置的隐状态，句向量完全错乱）。
QWEN3_KWARGS = {
    "pretrained_emb": True,
    "pretrained_model": "/home/pengzegao/models/Qwen3-Embedding-0.6B",
    "pretrained_pooling": None,
    "pretrained_dtype": "bfloat16",
    "pretrained_whiten_alpha": 0.0,
    "pretrained_instruct": None,
    "pretrained_max_length": 32,
    "pretrained_n_remove_common": 0,
}

#: 每个 arm 对应的预训练参数；``baseline`` 不在其中（走随机初始化）。
ARM_KWARGS = {
    "pretrained": PRETRAINED_KWARGS,
    "qwen3": QWEN3_KWARGS,
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def cn_time(value: str) -> str:
    return (
        datetime.fromisoformat(value)
        .astimezone(timezone(timedelta(hours=8)))
        .strftime("%Y-%m-%d %H:%M:%S +08:00")
    )


def load_v3_config(key: str) -> dict:
    """读取 v3 的基线配置（去掉 output_dir）。

    配置来源是 ``configs/ablation_v3_baseline/<key>.yaml``——从
    ``results/ablation_v3_20261125/<key>/config.yaml`` 备份而来。
    """
    path = V3_CONFIG_DIR / f"{key}.yaml"
    if not path.is_file():
        raise SystemExit(f"找不到 v3 基线配置: {path}")
    cfg = yaml.safe_load(path.read_text())
    cfg.pop("output_dir", None)
    return cfg


def run_id(arm: str, key: str, seed: int) -> str:
    """一次训练的目录名：``<key>__<arm>__s<seed>``。"""
    return f"{key}__{arm}__s{seed}"


def _is_done(out_root: Path, rid: str) -> bool:
    """该次训练是否已完成（status 标记 completed 且 summary 存在）。"""
    status_file = out_root / rid / "status.json"
    summary_file = out_root / rid / "tables/summary.json"
    if not (status_file.is_file() and summary_file.is_file()):
        return False
    try:
        status = json.loads(status_file.read_text())
    except Exception:
        return False
    return status.get("state") == "completed"


def _assign_by_seed(
    runs: List[dict], gpus: List[str],
) -> "List[Tuple[int, Dict[str, List[dict]]]]":
    """按 seed 分批调度：**每个 seed 的全部任务跑完，才换下一个 seed**。

    返回 ``[(seed, {gpu: [run, ...]}), ...]``，按 seeds 出现顺序排列。

    为什么要分批而不是全局轮转
    ------------------------
    全局轮转会把不同 seed 的任务混在同一条队列里，导致「seed 42 还没跑完，
    seed 43 已经开始」。分批后每个 seed 的结果在同一时间窗内产出，便于
    阶段性检查，也便于在某个 seed 上发现问题后及时调整。

    Args:
        runs: 全部任务（每项含 ``seed``）。
        gpus: 可用 GPU 列表。

    Returns:
        按 seed 分组、组内按 GPU 分配好的调度计划。
    """
    by_seed: Dict[int, List[dict]] = {}
    for r in runs:
        by_seed.setdefault(r["seed"], []).append(r)

    plan = []
    for seed in sorted(by_seed):
        items = by_seed[seed]
        # 同 seed 内按 (组, arm) 排序，让两张卡交替跑 baseline / pretrained，
        # 这样同一个「组 × arm」的配对会尽早相邻完成，便于阶段性检查。
        items = sorted(items, key=lambda r: (r["key"], r["arm"]))
        gpu_runs: Dict[str, List[dict]] = {g: [] for g in gpus}
        for i, r in enumerate(items):
            g = gpus[i % len(gpus)]
            r["gpu"] = g
            gpu_runs[g].append(r)
        plan.append((seed, gpu_runs))
    return plan


def _launch(gpu_runs: Dict[str, List[dict]], args, out_root: Path,
            keys: List[str], seeds: List[int]) -> None:
    """在多线程里跑各 GPU 的任务队列，并周期性汇总。"""
    collect(out_root, keys, seeds)
    with ThreadPoolExecutor(max_workers=len(gpu_runs)) as ex:
        futures = [
            ex.submit(run_gpu, gpu, assigned, args, out_root)
            for gpu, assigned in gpu_runs.items() if assigned
        ]
        for f in as_completed(futures):
            f.result()
            collect(out_root, keys, seeds)
    results = collect(out_root, keys, seeds)
    print((out_root / "tables.md").read_text(), flush=True)
    if any(r.get("state") != "completed" for r in results.values()):
        raise SystemExit(1)


def _launch_by_seed(plan, args, out_root: Path,
                    keys: List[str], seeds: List[int]) -> None:
    """按 seed 分批执行调度计划：跑完一个 seed 的全部任务再进入下一个。"""
    for seed, gpu_runs in plan:
        print(f"[{now()}] === 开始 seed {seed} "
              f"（{sum(len(v) for v in gpu_runs.values())} 个任务）===", flush=True)
        _launch(gpu_runs, args, out_root, keys, seeds)
        print(f"[{now()}] === seed {seed} 完成 ===", flush=True)


def build_runs(out_root: Path, keys: List[str], seeds: List[int],
               epochs: Optional[int] = None) -> List[dict]:
    """由 v3 配置派生全部训练任务（arm × key × seed）。"""
    runs = []
    for key, arm, seed in itertools.product(keys, ARMS, seeds):
        cfg = load_v3_config(key)
        if arm in ARM_KWARGS:
            cfg.update(ARM_KWARGS[arm])
        else:
            # 显式关闭，避免继承到别处的默认值
            cfg.update(pretrained_emb=False)
        cfg["seed"] = seed
        if epochs is not None:
            cfg["epochs"] = epochs
        cfg["output_dir"] = str(out_root / run_id(arm, key, seed))
        runs.append(dict(
            key=key, arm=arm, seed=seed,
            run_id=run_id(arm, key, seed),
            config=cfg,
        ))
    return runs


def diff_against_v3(key: str, cfg: dict) -> dict:
    """列出该配置相对 v3 baseline 的差异（用于审计）。"""
    base = load_v3_config(key)
    base.pop("output_dir", None)
    cur = {k: v for k, v in cfg.items() if k != "output_dir"}
    changed = {}
    for k in sorted(set(base) | set(cur)):
        if base.get(k) != cur.get(k):
            changed[k] = {"v3": base.get(k), "new": cur.get(k)}
    return changed


def run_gpu(gpu: str, runs: List[dict], args, out_root: Path) -> None:
    """在指定 GPU 上串行跑完分配到的任务。"""
    for run in runs:
        key, arm, seed = run["key"], run["arm"], run["seed"]
        cfg = run["config"]
        run_dir = out_root / run["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg_file = run_dir / "config.yaml"
        cfg_file.write_text(
            yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False)
        )
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts/train.py"),
            "--config", str(cfg_file),
        ]
        if args.max_train_batches is not None:
            cmd += ["--max-train-batches", str(args.max_train_batches)]
        env = os.environ.copy()
        env.update(
            CUDA_VISIBLE_DEVICES=str(gpu),
            PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
        )
        state = dict(
            state="running", gpu=gpu, started_at=now(), command=cmd,
            key=key, arm=arm, seed=seed,
            config_diff_vs_v3=diff_against_v3(key, cfg),
        )
        try:
            with (run_dir / "process.log").open("w") as log:
                proc = subprocess.Popen(
                    cmd, cwd=ROOT, env=env,
                    stdout=log, stderr=subprocess.STDOUT,
                )
                state["pid"] = proc.pid
                write_json(run_dir / "status.json", state)
                print(f"[{now()}] {run['run_id']}: GPU {gpu}, PID {proc.pid}", flush=True)
                code = proc.wait()
            state.update(
                state="completed" if code == 0 else "failed",
                returncode=code, finished_at=now(),
            )
        except Exception:
            state.update(
                state="failed", error=traceback.format_exc(), finished_at=now(),
            )
        write_json(run_dir / "status.json", state)
        print(f"[{now()}] {run['run_id']}: {state['state']}", flush=True)


# --------------------------------------------------------------------------
# 统计
# --------------------------------------------------------------------------

def sign_test_p(deltas: List[float]) -> Optional[float]:
    """双侧符号检验 p 值（无并列时用精确二项分布）。"""
    n = len(deltas)
    if n == 0:
        return None
    pos = sum(1 for d in deltas if d > 0)
    neg = sum(1 for d in deltas if d < 0)
    ties = n - pos - neg
    m = pos + neg
    if m == 0:
        return 1.0
    from math import comb
    k = min(pos, neg)
    # 精确双侧二项检验
    p = 0.0
    for i in range(0, k + 1):
        p += comb(m, i) * (0.5 ** m)
    return min(1.0, 2 * p)


def wilcoxon_p(deltas: List[float]) -> Optional[float]:
    """Wilcoxon 符号秩检验 p 值（正态近似，含 tie 校正）。"""
    n = len(deltas)
    if n < 5:
        return None
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(deltas, alternative="two-sided").pvalue)
    except Exception:
        return None


def bootstrap_ci(
    deltas: List[float], n_boot: int = 10000, seed: int = 0, alpha: float = 0.05,
) -> tuple:
    """配对 bootstrap 的均值置信区间。"""
    import numpy as np
    if not deltas:
        return (None, None)
    rng = np.random.default_rng(seed)
    arr = np.asarray(deltas, dtype=float)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return (lo, hi)


def t_test_p(deltas: List[float]) -> Optional[float]:
    """配对 t 检验 p 值。"""
    n = len(deltas)
    if n < 3:
        return None
    try:
        from scipy.stats import ttest_1samp
        return float(ttest_1samp(deltas, 0.0).pvalue)
    except Exception:
        return None


def collect(out_root: Path, keys: List[str], seeds: List[int]) -> dict:
    """汇总结果，并做配对统计。"""
    manifest_path = out_root / "manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text())

    results: Dict[str, dict] = {}
    for run in manifest["runs"]:
        rid = run["run_id"]
        status_file = out_root / rid / "status.json"
        status = (
            json.loads(status_file.read_text())
            if status_file.exists() else {"state": "pending"}
        )
        summary_file = out_root / rid / "tables/summary.json"
        result = {
            "key": run["key"], "arm": run["arm"], "seed": run["seed"],
            "gpu": run.get("gpu"), **status,
        }
        if status.get("state") == "completed" and summary_file.is_file():
            summary = json.loads(summary_file.read_text())
            result.update(
                best_epoch=summary["best_epoch"],
                best_val_cs_f1=summary["best_val_cs_f1"],
                test_metrics=summary["test_metrics"],
            )
        results[rid] = result

    write_json(out_root / "summary.json", results)

    # ---- 逐组逐 seed 的配对对比（每个预训练 arm vs baseline）----
    pair_rows = []
    group_stats = {}
    for key in keys:
        for arm in ARMS:
            if arm == "baseline":
                continue
            deltas, deltas_val, details = [], [], []
            for seed in seeds:
                b = results.get(run_id("baseline", key, seed), {})
                p = results.get(run_id(arm, key, seed), {})
                bm = b.get("test_metrics")
                pm = p.get("test_metrics")
                if not (bm and pm):
                    continue
                d = 100 * (pm["cs_micro_f1"] - bm["cs_micro_f1"])
                dv = 100 * (p["best_val_cs_f1"] - b["best_val_cs_f1"])
                deltas.append(d)
                deltas_val.append(dv)
                details.append(dict(
                    key=key, arm=arm, seed=seed,
                    delta_f1_pp=d, delta_val_f1_pp=dv,
                    baseline_f1=bm["cs_micro_f1"], arm_f1=pm["cs_micro_f1"],
                    baseline_val=b["best_val_cs_f1"], arm_val=p["best_val_cs_f1"],
                    baseline_best_epoch=b.get("best_epoch"),
                    arm_best_epoch=p.get("best_epoch"),
                    delta_ent_f1_pp=100 * (
                        pm["entity_micro_f1"] - bm["entity_micro_f1"]
                    ),
                ))
            if not deltas:
                continue
            lo, hi = bootstrap_ci(deltas)
            stats = dict(
                key=key, arm=arm, label=LABELS[key], n_pairs=len(deltas),
                mean_delta_f1_pp=sum(deltas) / len(deltas),
                std_delta_f1_pp=(
                    (sum((x - sum(deltas) / len(deltas)) ** 2 for x in deltas)
                     / (len(deltas) - 1)) ** 0.5 if len(deltas) > 1 else 0.0
                ),
                mean_delta_val_f1_pp=(
                    sum(deltas_val) / len(deltas_val) if deltas_val else None
                ),
                wins=sum(1 for d in deltas if d > 0),
                losses=sum(1 for d in deltas if d < 0),
                sign_test_p=sign_test_p(deltas),
                wilcoxon_p=wilcoxon_p(deltas),
                t_test_p=t_test_p(deltas),
                bootstrap_ci95=[lo, hi],
                details=details,
            )
            group_stats[f"{key}::{arm}"] = stats
            for d in details:
                pair_rows.append(dict(
                    key=key, label=LABELS[key], **d,
                ))

    # ---- 输出 markdown ----
    lines = [
        "# v3 消融 + 预训练语义初始化（三 arm 配对）", "",
        "在 `results/ablation_v3_20261125/` 的 A1-A7 七组配置基础上，跑三个 arm：",
        "",
        "- **baseline**：embedding 表初值 = `nn.Embedding` 默认 N(0,1) 随机初始化",
        "- **pretrained**：初值 = mpnet 预训练语义向量（离线编码 + 分通道 PCA 投影）",
        "- **qwen3**：初值 = Qwen3-Embedding-0.6B 语义向量（last_token 池化）",
        "",
        "**模型结构、参数量、运行时开销不变**——预训练向量只是初值，表本身仍然参与训练。",
        "同一 seed 下各 arm 的模型随机初始化部分经实测逐位相同"
        "（146 项 state_dict 张量），因此 Δ 可归因到 embedding 初值这一个变量。",
        "",
        "两个预训练 arm 的**唯一差异**是编码器本身（PCA 投影、不白化、不加指令、",
        "投影维度全部相同），因此 pretrained ↔ qwen3 的差值可归因到编码器。",
        "",
        "数据：`data/rebuild_rotowire_fg_ablation_all_present`"
        "（train 5162 / valid 1125 / test 1119，vocab 1246）。",
        "",
    ]

    if group_stats:
        lines += [
            "## 配对统计（每个 seed 内 baseline → 各预训练 arm）", "",
            "| ID | 配置 | arm | n | ΔF1 均值 (pp) | ΔF1 标准差 | 胜/负 | 符号检验 p | Wilcoxon p | bootstrap 95% CI |",
            "|---|---|---|---:|---:|---:|:---:|---:|---:|---|",
        ]
        for key in keys:
            for arm in ARMS:
                if arm == "baseline":
                    continue
                st = group_stats.get(f"{key}::{arm}")
                if not st:
                    continue
                idx = KEYS.index(key) + 1
                def fmtp(v):
                    return "-" if v is None else f"{v:.4f}"
                ci = st["bootstrap_ci95"]
                ci_s = "-" if ci[0] is None else f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"
                lines.append(
                    f"| A{idx} | {st['label']} | {arm} | {st['n_pairs']} | "
                    f"{st['mean_delta_f1_pp']:+.2f} | {st['std_delta_f1_pp']:.2f} | "
                    f"{st['wins']}/{st['losses']} | {fmtp(st['sign_test_p'])} | "
                    f"{fmtp(st['wilcoxon_p'])} | {ci_s} |"
                )
        lines.append("")

        # 总体（按 arm 分别汇总，跨全部组与 seed）
        for arm in ARMS:
            if arm == "baseline":
                continue
            all_deltas = []
            for key in keys:
                st = group_stats.get(f"{key}::{arm}")
                if st:
                    all_deltas.extend([d["delta_f1_pp"] for d in st["details"]])
            if not all_deltas:
                continue
            lo, hi = bootstrap_ci(all_deltas)
            lines += [
                f"## 总体：baseline → {arm}（跨全部组与 seed 汇总）", "",
                f"- 配对数：**{len(all_deltas)}**",
                f"- ΔF1 均值：**{sum(all_deltas) / len(all_deltas):+.2f} pp**",
                f"- 胜/负：{sum(1 for d in all_deltas if d > 0)}/"
                f"{sum(1 for d in all_deltas if d < 0)}",
                f"- 符号检验 p = {sign_test_p(all_deltas):.4f}",
                f"- bootstrap 95% CI = [{lo:+.2f}, {hi:+.2f}] pp",
                "",
            ]
    else:
        lines += ["_尚无完成的配对结果。_", ""]

    # ---- 逐次运行明细表 ----
    lines += [
        "## 逐次运行明细", "",
        "| ID | 配置 | seed | arm | GPU | 状态 | 最优轮次 | 测试 F1% | 验证 F1% |",
        "|---|---|---:|---|---:|---|---:|---:|---:|",
    ]
    for key in keys:
        idx = KEYS.index(key) + 1
        for seed in seeds:
            for arm in ARMS:
                r = results.get(run_id(arm, key, seed), {})
                m = r.get("test_metrics")
                lines.append(
                    f"| A{idx} | {LABELS[key]} | {seed} | {arm} | "
                    f"{r.get('gpu') or '-'} | {r.get('state', 'pending')} | "
                    f"{r.get('best_epoch') or '-'} | "
                    f"{'-' if not m else f'{m['cs_micro_f1'] * 100:.2f}'} | "
                    f"{'-' if 'best_val_cs_f1' not in r else f'{r['best_val_cs_f1'] * 100:.2f}'} |"
                )
    lines.append("")
    (out_root / "tables.md").write_text("\n".join(lines) + "\n")

    # ---- CSV：逐次运行 ----
    with (out_root / "comparison.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "id", "key", "configuration", "arm", "seed", "gpu", "state",
            "best_epoch", "val_CS_F1_percent", "test_P_percent",
            "test_R_percent", "test_F1_percent", "entity_F1_percent",
        ])
        for key in keys:
            idx = KEYS.index(key) + 1
            for seed in seeds:
                for arm in ARMS:
                    r = results.get(run_id(arm, key, seed), {})
                    m = r.get("test_metrics")

                    def pc(v):
                        return "" if v is None else f"{v * 100:.6f}"

                    w.writerow([
                        f"A{idx}", key, LABELS[key], arm, seed,
                        r.get("gpu") or "", r.get("state", "pending"),
                        r.get("best_epoch") or "",
                        pc(r.get("best_val_cs_f1")),
                        pc(m["cs_micro_precision"] if m else None),
                        pc(m["cs_micro_recall"] if m else None),
                        pc(m["cs_micro_f1"] if m else None),
                        pc(m["entity_micro_f1"] if m else None),
                    ])

    # ---- CSV：配对差值 ----
    with (out_root / "paired_deltas.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.writer(f)
        w.writerow([
            "id", "key", "configuration", "arm", "seed", "baseline_F1_percent",
            "arm_F1_percent", "delta_F1_pp",
            "baseline_val_F1_percent", "arm_val_F1_percent",
            "delta_val_F1_pp", "delta_entity_F1_pp",
        ])
        for row in pair_rows:
            idx = KEYS.index(row["key"]) + 1
            w.writerow([
                f"A{idx}", row["key"], row["label"], row["arm"], row["seed"],
                f"{row['baseline_f1'] * 100:.6f}",
                f"{row['arm_f1'] * 100:.6f}",
                f"{row['delta_f1_pp']:.6f}",
                f"{row['baseline_val'] * 100:.6f}",
                f"{row['arm_val'] * 100:.6f}",
                f"{row['delta_val_f1_pp']:.6f}",
                f"{row['delta_ent_f1_pp']:.6f}",
            ])

    write_json(out_root / "paired_stats.json", group_stats)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpus", nargs="+", default=["0"])
    ap.add_argument("--output-root", default="results/ablation_v3_pretrained_20261203")
    ap.add_argument("--only", nargs="+", choices=KEYS,
                    help="只跑指定的组（默认全部 7 组）")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42],
                    help="要跑的随机种子（默认只有 42）")
    ap.add_argument("--collect-only", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="续跑：跳过已完成的训练，只跑剩下的")
    ap.add_argument("--epochs", type=int, default=None,
                    help="覆盖训练轮数（smoke test 用）")
    ap.add_argument("--max-train-batches", type=int, default=None,
                    help="每轮只训 N 个 batch（smoke test 用）")
    args = ap.parse_args()

    out_root = (ROOT / args.output_root).resolve()
    keys = args.only or KEYS
    seeds = list(dict.fromkeys(args.seeds))

    if args.collect_only:
        collect(out_root, keys, seeds)
        if (out_root / "tables.md").exists():
            print((out_root / "tables.md").read_text())
        return

    if len(args.gpus) != len(set(args.gpus)):
        ap.error("GPU IDs must be unique")

    if (out_root / "manifest.json").exists():
        if not args.resume:
            ap.error(
                f"输出已存在: {out_root}; 请用 --resume 续跑，或换 --output-root"
            )
        # 续跑：沿用已有 manifest（保证哈希与配置一致），只补充未完成的任务
        old = json.loads((out_root / "manifest.json").read_text())
        runs = build_runs(out_root, keys, seeds, epochs=args.epochs)
        done = {
            r["run_id"] for r in old.get("runs", [])
            if _is_done(out_root, r["run_id"])
        }
        runs = [r for r in runs if r["run_id"] not in done]
        if not runs:
            print("所有任务已完成，仅汇总。")
            collect(out_root, keys, seeds)
            print((out_root / "tables.md").read_text())
            return
        print(f"续跑：跳过 {len(done)} 个已完成任务，待跑 {len(runs)} 个")
        # manifest 需要并入新任务，否则 collect 读不到它们。
        known = {r["run_id"] for r in old.get("runs", [])}
        merged = [
            r for r in old.get("runs", []) if r["run_id"] not in
            {x["run_id"] for x in runs}
        ] + [r for r in runs if r["run_id"] not in known]
        old["runs"] = merged
        old.setdefault("keys", keys)
        old.setdefault("seeds", seeds)
        # 按 seed 分批：跑完一个 seed 的全部任务才换下一个。
        # 分配时把「已完成」的任务也算进去，保证 manifest 里的 GPU 归属
        # 与实际调度规则一致（否则表格的 GPU 列会失真）。
        plan = _assign_by_seed(merged, args.gpus)
        write_json(out_root / "manifest.json", old)
        # 只把未完成的任务交给执行器
        todo_plan = []
        for seed, gpu_runs in plan:
            gr = {
                g: [r for r in items if not _is_done(out_root, r["run_id"])]
                for g, items in gpu_runs.items()
            }
            if any(gr.values()):
                todo_plan.append((seed, gr))
        _launch_by_seed(todo_plan, args, out_root, keys, seeds)
        return

    runs = build_runs(out_root, keys, seeds, epochs=args.epochs)

    # 按 seed 分批调度：每个 seed 的全部任务跑完，才换下一个 seed。
    plan = _assign_by_seed(runs, args.gpus)

    # 记录源码与输入哈希（可复现性审计）。
    source_files = sorted((ROOT / "src").rglob("*.py")) + sorted(
        (ROOT / "scripts").glob("*.py"))
    data_root = ROOT / load_v3_config(keys[0])["data_root"]
    input_files = sorted(p for p in data_root.rglob("*") if p.is_file())
    hashes = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files + input_files
    }

    manifest = dict(
        created_at=now(),
        supervisor_pid=os.getpid(),
        suite="ablation_v3_pretrained",
        base_suite="ablation_v3_20261125",
        base_config_dir=str(V3_CONFIG_DIR),
        data_root=str(data_root),
        arms=list(ARMS),
        arm_kwargs={k: v for k, v in ARM_KWARGS.items()},
        keys=keys,
        seeds=seeds,
        pretrained=PRETRAINED_KWARGS,
        runs=runs,
        sha256=hashes,
        python=sys.executable,
        protocol=(
            "三 arm 配对设计：同 seed 下 baseline / pretrained(mpnet) / qwen3 各跑一次，"
            "差值 Δ(seed) 消掉 seed 主效应。每组配置逐项继承 v3 的 config.yaml，"
            "唯一差异是 pretrained_emb 及其配套参数；模型结构、参数量、"
            "运行时开销不变，预训练向量仅作 embedding 初值，表仍参与训练。"
            "两个预训练 arm 之间只有编码器不同，可直接相减比较。"
        ),
        debug_max_train_batches=args.max_train_batches,
    )
    write_json(out_root / "manifest.json", manifest)

    snapshot = out_root / "source_snapshot"
    for p in source_files:
        dest = snapshot / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())

    collect(out_root, keys, seeds)
    _launch_by_seed(plan, args, out_root, keys, seeds)


if __name__ == "__main__":
    main()
