# 修正后链式消融结果（2026-12-16）

> 数据：`data/rebuild_rotowire_fg_ablation_all_present`（官方划分 5162/1125/1119）
> 环境：`/home/pengzegao/anaconda3/envs/HW/bin/python`，GPU 0–3
> 指标：CS = 预测三元组下标集合 vs GT content plan（micro 平均）
> 本报告当前结果全部为 **seed 42 单 seed**，早停 patience=6（按验证集 CS F1，min_delta=0）；旧口径结果已于 2026-12-16 清理。

---

## 1. 链式消融（修正后口径）

### 重跑结果（`paperfix_chain_20261216`，seed 42，d_model=600）

2026-12-16 按论文一致性修正后的代码重跑：结果 `results/ablation/paperfix_chain_20261216/<config>__s42/`（队列日志 `results/ablation/paperfix_chain_20261216_queue.log`，GPU 0–3、每卡 2 并发，C7 因 GPU3 有他人进程实际单跑）。口径统一为 `configs/main/rotowire_paperfix.yaml`：d_model=600、早停 patience=6；C1–C4 保持 v3 同口径 `triple_only`/`max_steps=40`（`max_entities=8, triples_per_entity=null` 对该路径不生效）；C5/C6 用层级预算 `max_entities=10, triples_per_entity=4`；C7 用全局预算 `max_steps=40`。七个 checkpoint 的 `vocab_itos` 均为 1233（仅 train 词表），与修正前 v2 的 1246 明确不同。

| 链 | 配置 | mode | $w_e$/$w_m$ | best ep | val CS F1 | **test CS F1** | Δ | Entity F1 | hier F1 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| 纯 | `c1_plain` | triple_only | 0/0 | 15 | 52.86 | **53.64** | — | 71.87 | 100.00 |
| + | `c2_entity_aware` | triple_only | 0/0 | 16 | 53.43 | **53.47** | -0.17 | 70.74 | 100.00 |
| + | `c3_lg1` | triple_only | 0/0 | 12 | 54.44 | **53.70** | +0.23 | 71.64 | 100.00 |
| + | `c4_lg2` | triple_only | 0/0 | 13 | 54.65 | **53.57** | -0.13 | 71.39 | 100.00 |
| + | `c5_constrained_entity_loss` | constrained | 1/0 | 10 | 57.09 | **57.00** | +3.44 | 77.08 | 100.00 |
| + | `c6_matching_loss` | constrained | 1/1 | 10 | 57.75 | **57.45** | +0.45 | 77.89 | 100.00 |
| 改 | `c7_unconstrained` | unconstrained | 1/1 | 7 | 53.33 | **54.84** | -2.62 | 76.87 | 76.42 |

每行 test 预测数均为 44760、GT 44084（C1–C4 固定 40 步 ×1119；C5/C6 为 10×4×1119），故行间差异不是长度差异。val 曲线均值±sd：C1 49.46±3.00，C2 50.78±1.91，C3 51.57±2.04，C4 51.96±2.05，C5 55.31±2.59，C6 55.61±2.50，C7 49.65±2.80。

与已清理的修正前 v2（patience=5、旧预算 8×5）历史记录对照：C1–C4 test 53.47–53.70（v2：53.27–55.21），编码器链仍在 ±0.2 pp 内打平，方向与旧结论一致（实体感知 −0.17、LG1 +0.23、LG2 −0.13）；但 C5/C6 从 ~53.7 跃升到 57.00/57.45（+3.2/+3.8），且 best epoch 从 v2 的 1 后移至 10、val 曲线均值高出约 4.5 pp —— 这是本次修正（实体无放回、组内自回归、Eq.11 状态只注入一次、[HOL] 排除、train-only 词表 + 新解码预算）共同作用的层级路径增益，与主模型同口径对照一致：C6 即完整模型，test 57.45（P 57.02/R 57.89），与单独重调预算的 paperfix 主运行 57.52 仅差 0.07（训练用预算 8×5、评估用 10×4 时为 57.33）。C7 在 40 步预算下 test 54.84、hier 76.42，仍低于 C6 的 −2.62；其 Entity F1 76.87 高于 C1–C4，说明差距在三元组全局指针而非实体分支。$L_m$ 边际仍小（C5→C6 +0.45，val 曲线均值 +0.30），单 seed 下不可定论。

结论更新：编码器组件（entity-aware、LG 层数）依旧不可区分；修正后层级 constrained 路径相对 triple_only 的增益约 +3.4~+3.9 pp（C4→C5/C6），不再是旧链“与 triple_only 打平”的结论。正式定论仍需多 seed；C7 若要公平比较需在验证集上另定全局预算。

---

> 2026-12-16 清理：旧链 `constrained_chain_20261215`、`_v2`、`_d256` 与旧 embedding 结果已从 `results/` 移除；本节仅保留修正后重跑结果。

## 2. 历史扩展实验（已清理）

> 预训练 embedding 初值、LOO 对照与旧链式结果均在 2026-12-16 清理时移出 `results/`；此处不再保留已失效的指标表。若需恢复，请从历史归档读取。

## 3. 结论

当前修正后单 seed 结果中，可确认的方向性结论是：实体指针监督（$L_e$）与层级 constrained 解码路径是有效的必要条件，C5/C6 相对 triple_only 高约 +3.4~3.9 pp；编码器组件（entity-aware、LG 层数）和 $L_m$ 的差异仍在 ±0.5 pp 内，不能定论。所有结果均为单 seed，按实验规范不得直接表述为统计显著。旧链、旧 embedding 初值与旧 OOV/LOO 结果已移出 `results/`，如需引用须重新按修正口径运行。
