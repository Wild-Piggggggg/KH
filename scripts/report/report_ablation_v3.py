"""Audit and report the completed v3 suite; no training or model evaluation."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,hashlib,json,math,sys

ROOT=Path('/home/pengzegao/KH2/KH')
OUT=ROOT/'results/ablation_v3_20261125'
manifest=json.loads((OUT/'manifest.json').read_text())
assert manifest['suite']=='ablation_v3_sum_state_only'
# Recompute metrics using the exact metric implementation saved at launch.
sys.path.insert(0,str(OUT/'source_snapshot/src'))
from skh.metrics.content_selection import evaluate_predictions
LABELS={
 'plain':'A1 Global（Plain Transformer）',
 'entity_aware':'A2 Local + Global（L+G 直接相加）',
 'entity_aware_lg1':'A3 + 1 LG Fusion',
 'entity_aware_lg2':'A4 + 2 LG Fusion（仅 Triple）',
 'entity_state':'A5 + Entity State Only（无实体预测）',
 'plus_entity':'A6 + Entity Prediction / Entity Loss',
 'plus_matching':'A7 + Matching Loss（完整 Hunter）'}
def read(path):return json.loads(path.read_text())
def metrics(rows):
    return evaluate_predictions(*[[set(r[f]) for r in rows] for f in
      ['pred_triples','pred_entities','gt_triples','gt_entities']],
      [r['triple_entity_ids'] for r in rows]).as_dict()
def cn_time(value):return datetime.fromisoformat(value).astimezone(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S +08:00')
data=Path(manifest['data']['root'])
test_map=read(data/'test/official_row_map.json')
train_map=read(data/'train/official_row_map.json')
expected={r['official_index'] for r in test_map if r['loaded']}
metadata={r['official_index']:r for r in test_map}
train_games={r['game_id'] for r in train_map if r['loaded']}
checks={'source_snapshot_hashes':0,'input_hashes':0,'all_runs_completed':True,
        'epochs_each':30,'test_samples_each':len(expected),'metrics_recomputed':True,
        'checkpoint_selection_verified':True,'data_unchanged_since_launch':True}
for name,digest in manifest['sha256'].items():
    if name.startswith(('src/','scripts/','configs/')) or name=='EQ11_ABLATION.md':
        p=OUT/'source_snapshot'/name;checks['source_snapshot_hashes']+=1
    else:p=ROOT/name;checks['input_hashes']+=1
    assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==digest, name
assert len(manifest['runs'])==7 and len(expected)==1119
runs={}
for i,run in enumerate(manifest['runs']):
    key=run['key'];p=OUT/key;state=read(p/'status.json');s=read(p/'tables/summary.json')
    assert state['state']=='completed' and state['returncode']==0,(key,state)
    assert s['config']==run['config'],key
    assert len(s['history'])==run['config']['epochs']==30
    assert [r['epoch'] for r in s['history']]==list(range(1,31))
    best=max(s['history'],key=lambda r:r['cs_micro_f1'])
    assert best['epoch']==s['best_epoch'] and math.isclose(best['cs_micro_f1'],s['best_val_cs_f1'])
    ckpt=p/'checkpoints/best.pt';assert ckpt.is_file() and ckpt.stat().st_size>0
    rows=read(p/'tables/test_predictions.json')
    assert len(rows)==len({r['sample_id'] for r in rows})==len(expected)
    assert {r['sample_id'] for r in rows}==expected
    for r in rows:
        assert len(r['pred_triples'])==40 and len(set(r['pred_triples']))==40
        assert all(0<=x<len(r['triple_entity_ids']) for x in r['pred_triples'])
        if key=='entity_state':assert r['pred_entities']==[]
    groups={'all':rows,
      'published_token_exact':[r for r in rows if metadata[r['sample_id']]['published_token_exact']],
      'published_token_conflict':[r for r in rows if not metadata[r['sample_id']]['published_token_exact']],
      'game_seen_in_train':[r for r in rows if metadata[r['sample_id']]['game_id'] in train_games],
      'game_not_seen_in_train':[r for r in rows if metadata[r['sample_id']]['game_id'] not in train_games]}
    gm={name:metrics(values) for name,values in groups.items()}
    for name,value in s['test_metrics'].items():assert math.isclose(value,gm['all'][name],rel_tol=1e-10,abs_tol=1e-12),(key,name)
    assert gm['published_token_exact']['n_samples']==1063 and gm['published_token_conflict']['n_samples']==56
    duration=(datetime.fromisoformat(state['finished_at'])-datetime.fromisoformat(state['started_at'])).total_seconds()
    r=dict(id=f'A{i+1}',key=key,label=LABELS[key],gpu=run['gpu'],state='completed',epochs=30,
      best_epoch=s['best_epoch'],best_val_cs_f1=s['best_val_cs_f1'],test_metrics=s['test_metrics'],
      strata=gm,history=s['history'],config=run['config'],started_at=cn_time(state['started_at']),
      finished_at=cn_time(state['finished_at']),duration_seconds=duration,
      checkpoint=str(ckpt),checkpoint_bytes=ckpt.stat().st_size,
      predictions=str(p/'tables/test_predictions.json'),
      entity_metric_semantics=('derived_from_triples_not_selector' if i<4 else 'not_applicable_no_predictions' if i==4 else 'entity_prediction_head'))
    runs[key]=r
deltas=[]
keys=list(runs)
for left,right in zip(keys,keys[1:]):
    deltas.append(dict(from_key=left,to_key=right,from_id=runs[left]['id'],to_id=runs[right]['id'],
        cs_f1_pp=100*(runs[right]['test_metrics']['cs_micro_f1']-runs[left]['test_metrics']['cs_micro_f1'])))
best_test=max(runs,key=lambda k:runs[k]['test_metrics']['cs_micro_f1'])
result=dict(suite=manifest['suite'],state='completed',training_started=True,training_completed=True,
    generated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),checks=checks,
    output_root=str(OUT),data=dict(manifest['data'],audit=read(data/'audit.json')),
    started_at=min(r['started_at'] for r in runs.values()),finished_at=max(r['finished_at'] for r in runs.values()),
    best_test_run=best_test,runs=runs,adjacent_deltas=deltas,
    protocol=manifest['protocol'],limitations=[
      '单 seed=42，不支持统计显著性或跨 seed 稳定性结论。',
      'CS 为 Hunter 表内 record-index 集合指标，并非论文从生成文本抽取事实后的端到端 CS。',
      'L_m 为分组期望实体 ID 平方差可微近似；LG 为现有重复门控，不是重复编码。',
      '词表/数值边界沿用 all-split 输入预处理；train/test 交叠和标签冲突按审计保留。',
      '输出固定 40 条是项目预算；无 EOS，长/短 gold 的覆盖受此规则影响。',
      'A5 无实体预测，其 Entity/Hierarchy 指标不适用；A1-A4 的实体来自 triple 反推，不可与实体预测头直接比较。',
      'A5-A7 实体状态不使用 GT entity 或实体选择反馈；按输入实体数更新；最终状态每个 triple 步注入。',
      '旧 manifest 的 indirect_gradient 说明含历史 teacher-forcing 字样；以 entity_training/entity_inference、源码快照和本报告为准。'])
(OUT/'analysis_summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
(OUT/'stratified_summary.json').write_text(json.dumps({k:r['strata'] for k,r in runs.items()},ensure_ascii=False,indent=2)+'\n')
with (OUT/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
    writer=csv.writer(f);writer.writerow(['id','configuration','gpu','epochs','best_epoch','validation_CS_F1_percent','test_P_percent','test_R_percent','test_F1_percent','entity_F1_percent_head_only','finished_at_Asia_Shanghai'])
    for r in runs.values():
        t=r['test_metrics'];writer.writerow([r['id'],r['label'],r['gpu'],30,r['best_epoch'],100*r['best_val_cs_f1'],100*t['cs_micro_precision'],100*t['cs_micro_recall'],100*t['cs_micro_f1'],100*t['entity_micro_f1'] if r['config']['planner_mode']=='entity_joint' else '',r['finished_at']])
lines=['# 七组消融 v3 完整实验整理','',f"版本：`{manifest['suite']}`。七组均完成30轮训练及beam=5测试，退出码均为0。",'',
 f"北京时间开始：{result['started_at']}；最后完成：{result['finished_at']}。",'',
 '## (a)(b) 编码器消融','',
 '| 组 | 配置 | GPU | 最佳轮次 | 验证F1% | 测试P% | 测试R% | 测试F1% |','|---|---|---:|---:|---:|---:|---:|---:|']
def mdrow(r):
    m=r['test_metrics'];return f"| {r['id']} | {r['label']} | {r['gpu']} | {r['best_epoch']} | {100*r['best_val_cs_f1']:.2f} | {100*m['cs_micro_precision']:.2f} | {100*m['cs_micro_recall']:.2f} | {100*m['cs_micro_f1']:.2f} |"
lines += [mdrow(runs[k]) for k in keys[:4]]
lines += ['','前四组均只运行Triple Selector，只优化L_k。A1仅G；A2同时计算L和G并直接相加；A3/A4分别启用1/2次LG Fusion。','',
 '## (c)(d) 选择器和监督消融','',
 '| 组 | 配置 | GPU | 最佳轮次 | 验证F1% | 测试P% | 测试R% | 测试F1% |','|---|---|---:|---:|---:|---:|---:|---:|']
lines += [mdrow(runs[k]) for k in keys[3:]]
lines += ['','A4与上一表最后一行共用同一次训练。A5开启实体池/decoder/状态投影，但完全不调用entity scorer、不预测实体、不使用GT entity。A6才接入实体预测和L_e；A7再加L_m。后三组共用同一无实体标签反馈的状态递推。','',
 '## 相邻比较：测试CS F1变化（百分点）','','| 对照 | 新增/变化 | ΔF1 |','|---|---|---:|']
descriptions=['增加Local Entity Attention，L+G直接相加','直接相加改为1次LG Fusion','LG次数1→2','仅增加实体隐藏状态路径','增加实体预测头及Entity Loss','增加Matching Loss']
for d,desc in zip(deltas,descriptions):lines.append(f"| {d['from_id']} → {d['to_id']} | {desc} | {d['cs_f1_pp']:+.2f} |")
lines += ['',f"本轮测试CS F1最高为A5：{100*runs[best_test]['test_metrics']['cs_micro_f1']:.2f}%。A4→A5提升{deltas[3]['cs_f1_pp']:.2f}个百分点；增加Entity Loss未观察到CS提升（{deltas[4]['cs_f1_pp']:+.2f}），再加Matching Loss下降{abs(deltas[5]['cs_f1_pp']):.2f}个百分点。这是单seed下的观察，不代表一般性定论。",'',
 '## 实体预测头诊断（只比较A6/A7）','','| 组 | Entity P% | Entity R% | Entity F1% | Hierarchy F1% |','|---|---:|---:|---:|---:|']
for key in keys[-2:]:
    r=runs[key];m=r['test_metrics'];lines.append(f"| {r['id']} | {100*m['entity_micro_precision']:.2f} | {100*m['entity_micro_recall']:.2f} | {100*m['entity_micro_f1']:.2f} | {100*m['hier_f1']:.2f} |")
lines += ['','A5日志中Entity/Hierarchy为0源于不输出实体，按不适用解释；A1-A4从已选triples派生实体，Hierarchy=100%按构造成立，均不与预测头做性能排序。','',
 '## 固定测试分组（诊断，不选模型）','','| 组 | 全部1119 F1% | token一致1063 F1% | token差异56 F1% | 训练已见比赛 F1% | 训练未见比赛 F1% |','|---|---:|---:|---:|---:|---:|']
for r in runs.values():lines.append('| '+r['id']+' | '+' | '.join(f"{100*r['strata'][g]['cs_micro_f1']:.2f}" for g in ['all','published_token_exact','published_token_conflict','game_seen_in_train','game_not_seen_in_train'])+' |')
counts={g:runs[keys[0]]['strata'][g]['n_samples'] for g in runs[keys[0]]['strata']}
lines += ['',f"分组样本数：{counts}。分组之间存在交叉，不把所有列相加。",'',
 '## 验证与共享协议','',
 '- 逐组核验退出码0、30个连续epoch、首个验证最高F1选择的best epoch及非空checkpoint。',
 '- 各组完整1119条测试预测，sample_id无缺失/重复；每条40个不重复triple；全部指标用启动时metrics源码重新计算并逐值对齐summary。',
 f"- 源码快照校验{checks['source_snapshot_hashes']}个文件，输入校验{checks['input_hashes']}个文件，与启动manifest完全一致。",
 '- 数据train/valid/test实际加载5162/1125/1119；train有70张缺表输入跳过，1393条待复核训练标签保留；test有56条发布token冲突按原标签保留。',
 '- d_model600、2层2头、dropout0.2、batch8、AdamW lr1e-4、30epochs、seed42；beam=1验证选择checkpoint，beam=5最终测试。',
 '- 七组全部为全局triple候选，无实体硬过滤；max_steps40；A6/A7最多输出8个实体，不反馈状态或约束triples。',
 '- 本次整理只读取完成的预测/历史并重算指标，没有重新训练、重跑模型推理或调整超参。','',
 '## 解释范围','']+['- '+n for n in result['limitations']]+['',
 '## 文件索引','',
 '- `manifest.json` / `source_snapshot/`：启动时配置、源码及输入哈希，原件不改。',
 '- `analysis_summary.json`：七组完整配置、曲线、指标、分组、相邻差值、审计结果。',
 '- `results.csv`：可导入表格的结果。`stratified_summary.json`：固定分组指标。',
 '- `<key>/checkpoints/best.pt`：七组验证选出的权重。',
 '- `<key>/tables/test_predictions.json`：完整测试预测；`summary.json`：逐轮历史和最终指标。',
 '- `REPORT_zh.md`：本报告。历史实验独立保留，不能把旧数值混入上述七组。']
(OUT/'REPORT_zh.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(state='completed',checks=checks,finished_at=result['finished_at'],best_test_run=best_test,
    results=[dict(key=k,best_epoch=r['best_epoch'],val_f1=round(100*r['best_val_cs_f1'],2),
      test_f1=round(100*r['test_metrics']['cs_micro_f1'],2)) for k,r in runs.items()],deltas=deltas),ensure_ascii=False,indent=2))
