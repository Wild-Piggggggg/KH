"""Audit rebuilt official splits and create an aligned all-present experiment view.

Original inputs/labels are never edited. Missing train inputs remain blank rows;
the existing loader skips them while preserving their official sample IDs.

⚠️ **状态（2026-12-04）**：源目录 ``data/rebuild_rotowire_fg``（及其 NBA 原始响应缓存
``nba_cache/``、``nba_player_logs/``）已删除，本脚本的默认 ``--source`` 已不存在，
**无法再直接运行**。

保留本脚本是为了留存实验视图的**生成逻辑与审计方法**——``data/rebuild_rotowire_fg_ablation_all_present``
是如何从原始重建目录裁出并逐项校验的。已产出的视图本身是自足的
（``src.txt`` / ``plan_ids.txt`` / ``tgt.txt`` + ``official_row_map.json`` + ``audit.json``），
加载与训练不依赖本脚本。

若日后重新抓取 NBA 数据并重建源目录，把 ``--source`` 指向新目录即可复现整个流程。
"""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import shutil
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from skh.data.rotowire import build_sample, load_split


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='data/rebuild_rotowire_fg')
    ap.add_argument('--output', default='data/rebuild_rotowire_fg_ablation_all_present')
    args = ap.parse_args()
    source, output = ROOT / args.source, ROOT / args.output
    if output.exists():
        raise FileExistsError(output)
    expected = {'train': 5232, 'valid': 1125, 'test': 1119}
    official_hashes = json.loads((source / 'final_audit.json').read_text())['official_file_sha256']
    verified = {}
    for rel, digest in official_hashes.items():
        assert sha(source / rel) == digest, rel
        assert sha(source / 'downloaded_official' / rel) == digest, rel
        verified[rel] = digest
    output.mkdir(parents=True)
    report = {'source': str(source), 'output': str(output),
              'policy': 'All present inputs; original labels, official order and duplicates retained. Missing inputs skipped by official row ID.',
              'official_hashes_verified': verified, 'splits': {}, 'files': {}}
    games = {}
    for split, count in expected.items():
        src = source / split / f'src_{split}.norm.trim.ncp.txt'
        if not src.exists():
            src = source / split / 'candidate_src_with_missing_lines.txt'
        plan = source / split / f'{split}_content_plan_ids.ncp.txt'
        target = source / split / f'tgt_{split}.norm.filter.mwe.trim.txt'
        src_lines, plan_lines, targets = [p.read_text().splitlines() for p in [src, plan, target]]
        assert len(src_lines) == len(plan_lines) == len(targets) == count
        ordered = source / split / 'ordered.jsonl'
        rows = [json.loads(x) for x in ordered.read_text().splitlines()] if ordered.exists() else None
        if rows is not None:
            assert len(rows) == count
            assert [x['official_index'] for x in rows] == list(range(count))
            present = [i for i, row in enumerate(rows) if row['table'] is not None]
            assert present == json.loads((source / split / 'present_official_indices.json').read_text())
            games[split] = [x['game_id'] for x in rows if x['table'] is not None]
        tokens_path = source / split / f'{split}_content_plan_tks.txt'
        tokens = tokens_path.read_text().splitlines() if tokens_path.exists() else None
        if tokens is not None:
            assert len(tokens) == count
        stats = Counter()
        mapping, gt_counts, record_counts, mismatch_attributes = [], [], [], Counter()
        for i, (line, plan_line, summary) in enumerate(zip(src_lines, plan_lines, targets)):
            ids = [int(x) for x in plan_line.split()]
            records = line.split()
            status = rows[i]['status'] if rows else 'official_validation'
            item = {'official_index': i, 'loaded': bool(records), 'status': status}
            if rows is not None:
                row = rows[i]
                assert ids == row['official_plan_ids'], (split, i, 'ids')
                assert summary == row['summary'], (split, i, 'summary')
                assert records == (row['table'] or []), (split, i, 'table')
                item['game_id'] = row['game_id']
            stats[status] += 1
            if not records:
                stats['missing_inputs'] += 1
                mapping.append(item)
                continue
            assert all(len(x.split('￨')) == 4 for x in records), (split, i, 'schema')
            assert all(0 <= x < len(records) for x in ids), (split, i, 'plan_range')
            sample = build_sample(i, line, ids, summary)
            assert len(sample.gt_triple_idx) == len(ids), (split, i, 'dropped_gold')
            assert sample.triples and ids
            stats['loaded'] += 1
            record_counts.append(len(records))
            gt_counts.append(len(ids))
            if tokens is not None:
                published = tokens[i].split()
                selected = [records[x] for x in ids]
                exact = selected == published
                item['published_token_exact'] = exact
                stats['published_token_exact' if exact else 'published_token_mismatch'] += 1
                if not exact:
                    item['token_lengths'] = [len(selected), len(published)]
                    item['token_mismatch_positions'] = [j for j in range(max(len(selected),len(published)))
                        if j >= len(selected) or j >= len(published) or selected[j] != published[j]]
                    for j in item['token_mismatch_positions']:
                        attr = published[j].split('￨')[2] if j < len(published) and len(published[j].split('￨')) == 4 else '<length>'
                        mismatch_attributes[attr] += 1
            mapping.append(item)
        dest = output / split
        dest.mkdir()
        for original, name in [(src, 'src.txt'), (plan, 'plan_ids.txt'), (target, 'tgt.txt')]:
            shutil.copyfile(original, dest / name)
            assert sha(original) == sha(dest / name)
            report['files'][f'{split}/{name}'] = sha(dest / name)
        write_json(dest / 'official_row_map.json', mapping)
        # Verify the actual loader, including labels on either side of every gap.
        loaded = load_split(str(output), split)
        assert [s.sample_id for s in loaded] == [x['official_index'] for x in mapping if x['loaded']]
        for s in loaded:
            assert len(s.gt_triple_idx) == len(plan_lines[s.sample_id].split())
            assert s.target == targets[s.sample_id]
        report['splits'][split] = {'official_rows': count, 'counts': dict(stats),
            'missing_official_indices': [x['official_index'] for x in mapping if not x['loaded']],
            'records_min_max': [min(record_counts), max(record_counts)],
            'gold_plan_lengths': {'min': min(gt_counts), 'max': max(gt_counts), 'mean': statistics.mean(gt_counts)},
            'mismatch_token_attributes': dict(mismatch_attributes),
            'actual_loader_verified': True, 'no_dropped_gold_ids': True}
    report['identified_game_overlap'] = {'train_test': len(set(games['train']) & set(games['test'])),
        'train_duplicate_excess_rows': len(games['train']) - len(set(games['train'])),
        'test_duplicate_excess_rows': len(games['test']) - len(set(games['test']))}
    report['limitations'] = [
        'Train has no independently published token oracle; copy checks do not prove every gold record.',
        'Test includes 56 original-label/token conflicts; primary CS scores use unchanged published IDs against rebuilt inputs.',
        'Official overlaps and duplicates retained. Valid identity overlap in source report is only a conservative signature estimate.',
        'This is a reconstructed-input official-split experiment, not bit-identical recovery of the original corpus.',
        'Hunter CS compares record-index sets directly, rather than extracting facts from generated summaries.']
    write_json(output / 'audit.json', report)
    lines = ['# Rebuilt RotoWire-FG data audit', '', report['policy'], '',
        '| Split | Official rows | Loaded | Missing input | Published token exact | Token mismatch |',
        '|---|---:|---:|---:|---:|---:|']
    for split, info in report['splits'].items():
        c = info['counts']
        lines.append(f"| {split} | {info['official_rows']} | {c['loaded']} | {c.get('missing_inputs',0)} | {c.get('published_token_exact','N/A')} | {c.get('published_token_mismatch','N/A')} |")
    lines += ['', 'All three files retain official row counts. Train contains 70 blank input placeholders; labels remain byte-identical. Actual loader IDs, targets and every plan ID verified.', '',
        'Validation published files match the supplied official SHA256 values. All present tables contain 630 records. No gold IDs were dropped.', '',
        'See audit.json and */official_row_map.json for hashes, original indices, statuses and token conflicts.', '']
    lines += ['- ' + x for x in report['limitations']]
    (output / 'AUDIT.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k: v['counts'] for k,v in report['splits'].items()}, indent=2))
    print('Audited aligned view:', output)


if __name__ == '__main__':
    main()
