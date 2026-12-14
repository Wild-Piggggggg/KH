"""消融配置的一致性自检。

消融实验的可信度完全依赖于"两行之间只差一个变量"。这类 bug 一旦发生，
结果不会报错，只会安静地给出不可比的数字——所以需要机器检查。

检查项：

1. **Table P 的 pretrained 行与 entity_aware_lg1 行逐项一致**，唯一差异是
   ``pretrained_emb``。任何其他差异都会让差值无法归因到预训练初始化。
2. ``--table all`` 仍然只包含原来的 V + VI 六行（新增行不得静默改变历史
   消融的运行时长与表格内容）。
3. 每一行的 ``planner_mode`` / ``max_steps`` / 解码预算符合其语义。
4. ``pretrained`` 走的是纯三元组指针路径，与 ``entity_aware_lg1`` 一致。

用法::

    python scripts/test_ablation_configs.py
"""

from __future__ import annotations

import importlib.util
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))

import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def check(name: str, cond: bool, detail: str = "") -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  {detail}" if detail else ""))
    return bool(cond)


def load_ablation_module():
    """加载 run_ablation.py（它不是包内模块，用文件路径导入）。"""
    spec = importlib.util.spec_from_file_location(
        "run_ablation", os.path.join(ROOT, "scripts", "run", "run_ablation.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def keys_for(mod, table: str, only=None):
    """复现 run_ablation.main() 里的 keys 选择逻辑。"""
    if only:
        return list(dict.fromkeys(
            "entity_aware_lg2" if k == "only_triple" else k for k in only
        ))
    if table == "all":
        return list(dict.fromkeys(
            k for t in ("V", "VI") for _, k, _ in mod.ROWS[t]
        ))
    return list(dict.fromkeys(k for _, k, _ in mod.ROWS[table]))


def main() -> None:
    mod = load_ablation_module()
    all_ok = True

    # ---------------- 1. Table P 两行严格可比 ----------------
    print("\n== 1. Table P: pretrained vs entity_aware_lg1 ==")
    base_cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "main", "rotowire_main.yaml")))
    lg1 = {**base_cfg, **mod.ABLATIONS["entity_aware_lg1"]}
    pre = {**base_cfg, **mod.ABLATIONS["pretrained"]}

    # 逐项对比，忽略 output_dir / pretrained_* 这些"预期的差异"
    IGNORE = {"output_dir"}
    diffs = []
    for k in sorted(set(lg1) | set(pre)):
        if k in IGNORE:
            continue
        if lg1.get(k) != pre.get(k):
            diffs.append((k, lg1.get(k), pre.get(k)))

    # 唯一允许的差异：pretrained_emb
    unexpected = [d for d in diffs if d[0] != "pretrained_emb"]
    ok = check("除 pretrained_emb 外无其他差异", not unexpected,
               f"意外差异: {unexpected}" if unexpected else "")
    ok &= check("pretrained_emb 是唯一差异",
                [d[0] for d in diffs] == ["pretrained_emb"],
                f"差异项: {[d[0] for d in diffs]}")
    ok &= check("baseline 未启用预训练", not lg1.get("pretrained_emb"))
    ok &= check("pretrained 行启用预训练", bool(pre.get("pretrained_emb")))
    all_ok &= ok

    # ---------------- 2. planner 路径一致 ----------------
    print("\n== 2. planner 路径与解码预算 ==")
    ok = True
    ok &= check("两行 planner_mode 相同",
                lg1.get("planner_mode") == pre.get("planner_mode"),
                f"{lg1.get('planner_mode')} vs {pre.get('planner_mode')}")
    ok &= check("两行 max_steps 相同",
                lg1.get("max_steps") == pre.get("max_steps"),
                f"{lg1.get('max_steps')} vs {pre.get('max_steps')}")
    ok &= check("两行走纯三元组指针路径",
                pre.get("planner_mode") == "triple_only",
                str(pre.get("planner_mode")))
    ok &= check("两行解码预算一致",
                lg1.get("max_entities") == pre.get("max_entities")
                and lg1.get("triples_per_entity") == pre.get("triples_per_entity"))
    # Table V 的四行都必须是 triple_only
    for k in ("plain", "entity_aware", "entity_aware_lg1", "entity_aware_lg2"):
        ok &= check(f"Table V 行 {k} 是 triple_only",
                    mod.ABLATIONS[k].get("planner_mode") == "triple_only",
                    str(mod.ABLATIONS[k].get("planner_mode")))
    all_ok &= ok

    # ---------------- 3. --table all 的语义 ----------------
    print("\n== 3. --table all 的行集合 ==")
    keys_all = keys_for(mod, "all")
    expected = ["plain", "entity_aware", "entity_aware_lg1", "entity_aware_lg2",
                "plus_entity", "plus_matching"]
    ok = check("all 仍是原来的 6 行", keys_all == expected, str(keys_all))
    ok &= check("all 不含 pretrained", "pretrained" not in keys_all)
    ok &= check("--table P 只跑 pretrained", keys_for(mod, "P") == ["pretrained"],
                str(keys_for(mod, "P")))
    ok &= check("--only 可指定 pretrained",
                keys_for(mod, "all", ["pretrained", "entity_aware_lg1"])
                == ["pretrained", "entity_aware_lg1"])
    all_ok &= ok

    # ---------------- 4. 损失权重语义 ----------------
    print("\n== 4. 损失权重 ==")
    ok = True
    ok &= check("pretrained 行只用 triple loss",
                pre.get("w_entity") == 0 and pre.get("w_matching") == 0)
    ok &= check("两行损失权重相同",
                lg1.get("w_triple") == pre.get("w_triple")
                and lg1.get("w_entity") == pre.get("w_entity")
                and lg1.get("w_matching") == pre.get("w_matching"))
    all_ok &= ok

    print("\n" + ("全部通过" if all_ok else "存在失败项"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
