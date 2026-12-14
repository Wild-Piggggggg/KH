"""Validate completed rebuilt-data ablations and report fixed test strata."""
from pathlib import Path
import argparse
import json
import math
import sys
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from skh.metrics.content_selection import evaluate_predictions


def evaluate(rows):
    return evaluate_predictions(*[[set(r[field]) for r in rows] for field in
        ['pred_triples', 'pred_entities', 'gt_triples', 'gt_entities']],
        [r['triple_entity_ids'] for r in rows]).as_dict()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-root', default='results/ablation_rebuilt_20261125')
    args = ap.parse_args()
    output = ROOT / args.output_root
    manifest = json.loads((output / 'manifest.json').read_text())
    data = Path(manifest['data']['root'])
    audit = json.loads((data / 'audit.json').read_text())
    train_map = json.loads((data / 'train/official_row_map.json').read_text())
    test_map = json.loads((data / 'test/official_row_map.json').read_text())
    train_games = {x['game_id'] for x in train_map if x['loaded']}
    expected_ids = {x['official_index'] for x in test_map if x['loaded']}
    metadata = {x['official_index']: x for x in test_map}
    results = {}
    for run in manifest['runs']:
        key = run['key']
        d = output / key
        state = json.loads((d / 'status.json').read_text())
        assert state['state'] == 'completed' and state['returncode'] == 0, (key, state)
        summary = json.loads((d / 'tables/summary.json').read_text())
        rows = json.loads((d / 'tables/test_predictions.json').read_text())
        assert len(rows) == len(expected_ids) == len({x['sample_id'] for x in rows})
        assert {x['sample_id'] for x in rows} == expected_ids
        assert len(summary['history']) == run['config']['epochs'] == 30
        best = max(summary['history'], key=lambda x: x['cs_micro_f1'])
        assert best['epoch'] == summary['best_epoch']
        assert math.isclose(best['cs_micro_f1'], summary['best_val_cs_f1'])
        groups = {'all': rows,
            'published_token_exact': [x for x in rows if metadata[x['sample_id']]['published_token_exact']],
            'published_token_conflict': [x for x in rows if not metadata[x['sample_id']]['published_token_exact']],
            'game_seen_in_train': [x for x in rows if metadata[x['sample_id']]['game_id'] in train_games],
            'game_not_seen_in_train': [x for x in rows if metadata[x['sample_id']]['game_id'] not in train_games]}
        metrics = {name: evaluate(values) for name, values in groups.items()}
        for name, value in summary['test_metrics'].items():
            assert math.isclose(value, metrics['all'][name], rel_tol=1e-10, abs_tol=1e-12), (key,name)
        assert metrics['published_token_exact']['n_samples'] == 1063
        assert metrics['published_token_conflict']['n_samples'] == 56
        results[key] = {'best_epoch': summary['best_epoch'], 'best_val_cs_f1': summary['best_val_cs_f1'],
                        'gpu': run['gpu'], 'test_groups': metrics}
    report = {'created_at': datetime.now(timezone.utc).isoformat(), 'audit': audit,
              'checks': 'All 6 processes completed; 30 epochs each; validation best selection and full 1119 test predictions independently verified.',
              'runs': results}
    (output / 'stratified_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    lines = ['# 重建官方划分消融实验', '', report['checks'], '',
        '实际加载 train/valid/test = 5162/1125/1119。官方 train 的 70 条缺表记录保留行号并跳过；1393 条待复核训练记录和 56 条有 token 差异的测试记录全部保留原标签。', '',
        'CS 是 Hunter 对表内 record-index 集合的直接评测，不能等同论文从生成文本抽取事实后的 CS。', '',
        '| 配置 | 最佳轮次 | 验证 CS F1% | 测试 P% | R% | F1% | 一致1063条 F1% | 差异56条 F1% |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,r in results.items():
        m=r['test_groups']['all'];exact=r['test_groups']['published_token_exact'];conflict=r['test_groups']['published_token_conflict']
        lines.append(f"| {key} | {r['best_epoch']} | {100*r['best_val_cs_f1']:.2f} | {100*m['cs_micro_precision']:.2f} | {100*m['cs_micro_recall']:.2f} | {100*m['cs_micro_f1']:.2f} | {100*exact['cs_micro_f1']:.2f} | {100*conflict['cs_micro_f1']:.2f} |")
    lines += ['', 'Table V 为前四行；Table VI 为 entity_aware_lg2、plus_entity、plus_matching，Only Triple 共用同一次训练。', '',
        '全部配置 seed=42、d_model=600、2层2头、dropout=0.2、batch_size=8、AdamW lr=1e-4、30轮；每轮 greedy 验证选 checkpoint，最终测试 beam=5。', '',
        'Triple-only 使用全局三元组指针与40步预算；加入 Entity/Matching 后使用层级路径与8实体×5三元组预算。这是项目既有阶段式模型对照。匹配损失沿用可微期望实体ID近似；LG fusion 沿用重复门控实现。', '',
        '词表及数值边界沿用 all-split 输入预处理；测试标签未参与训练或超参选择。单seed不提供跨seed方差。', '',
        '保留官方划分中的重复和重叠，已定位 train/test 重叠177场比赛。分组指标和样本数见 stratified_summary.json；未见于训练的比赛分组仅作补充诊断。', '',
        '修正辅助层级一致性指标分母：它比较预测三元组映射的实体集合与预测实体集合，取值在[0,1]，不影响训练、CS或checkpoint选择。Triple-only该值按构造恒为1，无独立性能含义。', '',
        '数据审计：'+str(data / 'AUDIT.md'), '逐条行号和标签差异：'+str(data / 'test/official_row_map.json'), '',
        '完整配置、输入与源码SHA256、Git状态差异和源码快照见 manifest.json、source.diff、source_snapshot/。测试预测见各组 tables/test_predictions.json。']
    (output / 'REPORT_zh.md').write_text('\n'.join(lines)+'\n')
    print((output / 'REPORT_zh.md').read_text())


if __name__ == '__main__':
    main()
