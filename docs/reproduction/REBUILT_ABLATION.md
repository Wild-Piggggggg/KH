> 历史说明：当前消融定义已更新为 v3（L+G 直接相加、A5 仅实体状态且不预测实体）。完整现行方案和历史目录对应见 [EQ11_ABLATION.md](EQ11_ABLATION.md)。下文保留原实验背景，不作为新七组配置或新成绩。

# 重建 RotoWire-FG 消融实验（2026-11-25）

远程项目 `/home/pengzegao/KH2/KH`。原始重建目录 `data/rebuild_rotowire_fg` 曾只读保留，已于 2026-12-04 连同其 NBA 原始响应缓存一并删除；此前900/112/113实验和checkpoint保留。

数据检查：官方train/valid/test共5232/1125/1119行；train缺70张输入表，因此实际加载5162/1125/1119。所有可用输入均630条记录；每个原始plan ID有效且经过解析后不丢失。valid的1125条与发布plan tokens逐条一致；test有1063条一致、56条差异。训练集没有官方token oracle，3769条copy检查通过不能理解为全字段gold证明，另1393条需复核记录按用户选择全部保留。

实验视图 `data/rebuild_rotowire_fg_ablation_all_present` 由 `scripts/prepare_rebuilt_ablation.py` 生成，保留原始行号、原标签文件字节和缺表空行。实际loader只跳过这70个空输入，sample_id仍对应official_index。标签原件、ordered.jsonl、候选输入、源目录和validation哈希均交叉核验。详见视图内 `AUDIT.md`、`audit.json` 和各split的 `official_row_map.json`。

> **2026-12-04 清理**：生成视图的源目录 `data/rebuild_rotowire_fg`（含 `ordered.jsonl`、
> `candidate_src_with_missing_lines.txt` 等溯源中间产物）已删除。
> `scripts/prepare_rebuilt_ablation.py` 因此无法再直接运行（默认 `--source` 已不存在），
> 保留作方法学溯源。已产出的实验视图**自足**：每个 split 的 `src.txt` / `plan_ids.txt` /
> `tgt.txt` + `official_row_map.json` 加上 `audit.json`（含当时校验的 12 个官方文件
> SHA-256、行数、重叠统计与局限说明）足以支撑加载、训练与审计。

完整复现命令：

```bash
cd /home/pengzegao/KH2/KH
/home/pengzegao/anaconda3/envs/HW/bin/python scripts/run/run_ablation.py --config configs/legacy/rotowire_rebuilt.yaml --gpus 0 1 2 3 4 5 --output-root results/ablation_rebuilt_20261125
/home/pengzegao/anaconda3/envs/HW/bin/python scripts/report_rebuilt_ablation.py --output-root results/ablation_rebuilt_20261125
```

本次实际使用独立session的workflow，先运行消融，再自动生成中文报告及分组指标；SSH断开后继续。启动器与日志已随中间产物清理；结果目录 `results/ablation_rebuilt_20261125/` 保留（checkpoint 已删，summary/manifest/报告归档在 `results/_archive/`）。若重跑，应换全新output-root以避免覆盖。

六组：plain、entity_aware、entity_aware_lg1、entity_aware_lg2、plus_entity、plus_matching，GPU依次0到5；Table V后四行中的最后一行与Table VI第一行共用entity_aware_lg2。前四组均走triple_only路径，仅Triple Loss；后两组constrained路径，分别增加Entity Loss、Matching Loss。严格沿用此前用户澄清的Only Triple定义和解码约定，见 `TRIPLE_ONLY_FIX.md`。

共享d_model600、2层2头、dropout0.2、30轮、batch8、AdamW lr1e-4、seed42。每轮验证greedy CS F1选checkpoint，最终测试beam5。triple_only输出40条预算；层级路径8实体×5条预算。采用此前验证选出的预算，不在本轮test上调参。词表和数值边界仍使用all-split输入，沿用既有transductive设置。LG fusion仍为重复门控，Matching Loss为可微期望实体ID近似。以上设置与论文端到端生成评测不等价，不能把record-index CS绝对分数直接当作论文CS复现。

辅助指标修正：旧hierarchy numerator来自预测集合一致性，但recall denominator用了gold实体数量，可能超过100%。本轮将denominator改为预测实体集合大小，并排除无效索引，见 `scripts/test_hierarchy_metrics.py`。不改变CS、训练损失或checkpoint选择。triple_only的层级一致性按构造恒为1，仅作结构检查。

`results/ablation_rebuilt_20261125` 保存manifest、数据和源码SHA256、source_snapshot、source.diff、environment.json、各组config/status/log/checkpoint。每组 `tables/test_predictions.json` 保留全部测试预测；最后 `stratified_summary.json` 和 `REPORT_zh.md` 分别报告全部1119条、token一致1063条、冲突56条，以及是否已见于训练比赛的分组。原始划分的重复和177场train/test重叠比赛均保留；分组报告不用于选模型。

验证记录：六组32维、1轮、2训练batch的端到端smoke已全部成功，（该 smoke 目录已清理）。smoke训练样本含最长104步plan，test含最长114步plan。既有model、triple_only和ablation回归检查均通过。smoke分数不用于正式结论。
