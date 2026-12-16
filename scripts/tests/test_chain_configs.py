"""Chained ablation configs must stay on one comparable caliber.

The C1-C5 chain used to compare encoder components while the planner had an
untrained entity pointer (``w_entity=0``): constrained/grouped inference then
gated the triple pool down to 1-2 entities per sample, so the encoder deltas were
uninterpretable. These checks pin the fixed chain:

1. C1-C4 (encoder chain) are ``triple_only`` with ``w_entity=w_matching=0``,
   i.e. the same caliber as the v3 A1-A4 rows.
2. Consecutive configs differ in exactly one component variable.
3. Any run that enables the hierarchical planner keeps ``w_entity=1``.
4. ``triple_only`` never asks for the entity/matching losses.

Usage::

    python scripts/tests/test_chain_configs.py
"""
from __future__ import annotations

import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CHAIN_DIR = os.path.join(ROOT, "configs", "ablation", "constrained_chain")
CHAIN = [
    "c1_plain",
    "c2_entity_aware",
    "c3_lg1",
    "c4_lg2",
    "c5_constrained_entity_loss",
    "c6_matching_loss",
    "c7_unconstrained",
]
# The single component each row adds on top of the previous one.
COMPONENT = {
    "c2_entity_aware": "entity_aware",
    "c3_lg1": "n_fusion",
    "c4_lg2": "n_fusion",
    "c5_constrained_entity_loss": "planner_mode",
    "c6_matching_loss": "w_matching",
    "c7_unconstrained": "planner_mode",
}
# C4 -> C5 is a phase boundary, not a component comparison: the chain switches
# from the encoder-only path to the hierarchical planner, which also brings the
# entity loss and the tuned hierarchical decode budget (max_entities=10,
# triples_per_entity=4, max_steps=128; validation-tuned on the paperfix main
# run, confidence/entropy stopping removed). All rows share d_model=600 and
# early_stop_patience=6 with configs/main/rotowire_paperfix.yaml.
# C6 -> C7 switches to the global pointer, which has no EOS/stop rule at
# inference, so its step budget must stay explicit (40, like triple_only).
PHASE_BOUNDARY = {
    "c5_constrained_entity_loss": ["max_entities", "max_steps", "planner_mode", "triples_per_entity", "w_entity"],
    "c7_unconstrained": ["max_steps", "planner_mode"],
}


def check(name: str, cond: bool, detail: str = "") -> bool:
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def load(name: str) -> dict:
    path = os.path.join(CHAIN_DIR, f"{name}.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    all_ok = True
    cfgs = {name: load(name) for name in CHAIN}

    print("\n== 1. 编码器链 C1-C4 与 v3 同口径（triple_only） ==")
    for name in CHAIN[:4]:
        cfg = cfgs[name]
        all_ok &= check(
            f"{name} 是 triple_only", cfg.get("planner_mode") == "triple_only",
            str(cfg.get("planner_mode")),
        )
        all_ok &= check(
            f"{name} 不使用实体/匹配损失",
            cfg.get("w_entity") == 0 and cfg.get("w_matching") == 0,
            f"w_e={cfg.get('w_entity')} w_m={cfg.get('w_matching')}",
        )
    v3 = yaml.safe_load(open(os.path.join(ROOT, "configs", "ablation", "v3", "plain.yaml")))
    all_ok &= check(
        "C1 的 planner/解码预算与 v3 plain 一致",
        cfgs["c1_plain"].get("planner_mode") == v3.get("planner_mode")
        and cfgs["c1_plain"].get("max_steps") == v3.get("max_steps")
        and cfgs["c1_plain"].get("max_entities") == v3.get("max_entities")
        and cfgs["c1_plain"].get("triples_per_entity") == v3.get("triples_per_entity"),
    )

    print("\n== 1b. 全链与 paperfix 主配置同一口径 ==")
    paperfix = yaml.safe_load(open(os.path.join(ROOT, "configs", "main", "rotowire_paperfix.yaml")))
    for name, cfg in cfgs.items():
        all_ok &= check(
            f"{name} 与主配置同口径 (d600/patience6/seed42/beam5)",
            cfg.get("d_model") == paperfix.get("d_model") == 600
            and cfg.get("early_stop_patience") == paperfix.get("early_stop_patience") == 6
            and cfg.get("seed") == paperfix.get("seed") == 42
            and cfg.get("beam_size") == paperfix.get("beam_size") == 5,
            f"d={cfg.get('d_model')} patience={cfg.get('early_stop_patience')}",
        )
    all_ok &= check(
        "C5/C6 层级预算与主配置一致 (maxE=10,tpe=4)",
        cfgs["c5_constrained_entity_loss"].get("max_entities") == paperfix.get("max_entities") == 10
        and cfgs["c6_matching_loss"].get("triples_per_entity") == paperfix.get("triples_per_entity") == 4,
    )

    print("\n== 2. 相邻两行只差一个组件（C4->C5 是阶段边界） ==")
    ignored = {"output_dir", "_note"}
    for prev, cur in zip(CHAIN, CHAIN[1:]):
        a, b = cfgs[prev], cfgs[cur]
        diffs = sorted(k for k in set(a) | set(b)
                       if k not in ignored and a.get(k) != b.get(k))
        if cur in PHASE_BOUNDARY:
            all_ok &= check(f"{prev} -> {cur} 只切换阶段（planner+损失+解码预算）",
                            diffs == sorted(PHASE_BOUNDARY[cur]),
                            f"实际差异: {diffs}")
            continue
        expected = COMPONENT[cur]
        all_ok &= check(f"{prev} -> {cur} 唯一差异是 {expected}",
                        diffs == [expected], f"实际差异: {diffs}")

    print("\n== 3. 层级 planner 必须带实体监督 ==")
    for name, cfg in cfgs.items():
        if cfg.get("planner_mode") in ("constrained", "unconstrained"):
            all_ok &= check(
                f"{name} 保留 w_entity=1", cfg.get("w_entity") == 1,
                f"w_entity={cfg.get('w_entity')}",
            )

    print("\n== 4. triple_only 不接受实体/匹配损失 ==")
    for name, cfg in cfgs.items():
        if cfg.get("planner_mode") == "triple_only":
            all_ok &= check(
                f"{name} w_entity=w_matching=0",
                cfg.get("w_entity") == 0 and cfg.get("w_matching") == 0,
            )

    print("\n" + ("全部通过" if all_ok else "存在失败项"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
