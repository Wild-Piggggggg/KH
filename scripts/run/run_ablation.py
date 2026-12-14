"""Table V/VI ablations, one independent training process per physical GPU.

Table V uses ONLY triple loss. Table VI fixes two LG fusions; its first
row is the SAME run as Table V's last row. The six distinct configurations
use identical data, optimizer, seed, validation checkpoint selection and
explicit decoder budgets. Pure triple decoding uses 40 total steps; hierarchical
decoding retains the prior validation-selected 8 entities x 5 triples.

python scripts/run/run_ablation.py --gpus 0 1 2 3 4 5
python scripts/run/run_ablation.py --collect-only --output-root results/ablation_20261125
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[2]
PAPER_TABLE_V = {
    'plain': {'p': 43.68, 'r': 61.41, 'f1': 51.11},
    'entity_aware': {'p': 45.38, 'r': 62.95, 'f1': 52.71},
    'entity_aware_lg1': {'p': 46.53, 'r': 64.10, 'f1': 54.07},
    'entity_aware_lg2': {'p': 46.88, 'r': 65.07, 'f1': 54.49},
}
PAPER_TABLE_VI = {
    'only_triple': {'p': 46.88, 'r': 65.07, 'f1': 54.49},
    'plus_entity': {'p': 49.22, 'r': 68.24, 'f1': 57.03},
    'plus_matching': {'p': 50.16, 'r': 71.61, 'f1': 57.25},
}
ABLATIONS = {
    'plain': dict(entity_aware=False, n_fusion=0, w_triple=1., w_entity=0., w_matching=0.),
    'entity_aware': dict(entity_aware=True, n_fusion=0, w_triple=1., w_entity=0., w_matching=0.),
    'entity_aware_lg1': dict(entity_aware=True, n_fusion=1, w_triple=1., w_entity=0., w_matching=0.),
    'entity_aware_lg2': dict(entity_aware=True, n_fusion=2, w_triple=1., w_entity=0., w_matching=0.),
    'plus_entity': dict(entity_aware=True, n_fusion=2, w_triple=1., w_entity=1., w_matching=0.),
    'plus_matching': dict(entity_aware=True, n_fusion=2, w_triple=1., w_entity=1., w_matching=1.),
    # 预训练语义初始化：与 entity_aware_lg1 逐项相同，唯一差异是 embedding
    # 表的初值来自预训练语义向量（表本身仍参与训练）。用于隔离该变量的效应。
    'pretrained': dict(entity_aware=True, n_fusion=1, w_triple=1., w_entity=0., w_matching=0.,
                       pretrained_emb=True),
}
# Only Triple means a pure triple-pointer path in both training and inference.
# Keep the encoder ablations, but bypass all entity-selector computations.
# ``pretrained`` 必须与 ``entity_aware_lg1`` 走**完全相同**的 planner 路径与
# 解码预算，否则两行的差异就不能归因到"预训练初始化"这一个变量。
for _key in ('plain', 'entity_aware', 'entity_aware_lg1', 'entity_aware_lg2', 'pretrained'):
    ABLATIONS[_key].update(planner_mode='triple_only', max_steps=40)

ROWS = {
    'V': [('plain', 'plain', 'Plain Transformer Encoder'),
          ('entity_aware', 'entity_aware', '+ Entity-Aware'),
          ('entity_aware_lg1', 'entity_aware_lg1', '+ Entity-Aware + 1 LG fusion'),
          ('entity_aware_lg2', 'entity_aware_lg2', '+ Entity-Aware + 2 LG fusion')],
    'VI': [('only_triple', 'entity_aware_lg2', 'Only Triple Loss'),
           ('plus_entity', 'plus_entity', '+ Entity Loss'),
           ('plus_matching', 'plus_matching', '+ Entity Loss + Matching Loss')],
    'P': [('pretrained', 'pretrained', '+ Pretrained Semantic Init')],
}


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def collect(out_root):
    manifest = json.loads((out_root / 'manifest.json').read_text())
    results = {}
    for run in manifest['runs']:
        key = run['key']
        status_file = out_root / key / 'status.json'
        status = json.loads(status_file.read_text()) if status_file.exists() else {'state': 'pending'}
        summary_file = out_root / key / 'tables/summary.json'
        result = {'key': key, 'gpu': run['gpu'], **status}
        if status['state'] == 'completed' and summary_file.exists():
            summary = json.loads(summary_file.read_text())
            result.update(best_epoch=summary['best_epoch'],
                          best_val_cs_f1=summary['best_val_cs_f1'],
                          test_metrics=summary['test_metrics'])
        results[key] = result
    write_json(out_root / 'summary.json', results)
    data = manifest.get('data', {})
    counts = data.get('loaded_counts', {})
    description = (f"Data: {data.get('root', 'data/rebuild_rotowire_fg_ablation_all_present')}; loaded counts: {counts}."
                   if data else 'Legacy data: train/val/test = 900/112/113.')
    lines = ['# Table V / VI reproduction', '', description,
             data.get('policy', 'Legacy reduced-data experiment.'),
             'CS is direct record-index set P/R/F1 for the Hunter, not fact extraction from generated text.',
             'Shared protocol: 30 epochs unless overridden; best validation CS F1; beam=5.',
             'Triple-only: 40 total steps. Hierarchical: max_entities=8, triples_per_entity=5. No test-set tuning. V last row and VI first row share one run.',
             'Matching loss uses grouped expected-ID squared error as a differentiable relaxation of Eq.14.',
             'Vocabulary/bucket bounds retain the existing all-split input preprocessing (transductive); no held-out labels train the model.',
             'LG fusion retains the existing repeated-gating implementation, not repeated local/global re-encoding.',
             'Revised Only Triple rows bypass entity states/selection in training and inference, and point globally at actual triples.',
             'They use a fixed total budget of 40 (= previous 8 x 5 cap), no entity budgets; this is a project decode convention, not a paper-specified length.',
             'Table P is an extension beyond the paper: the embedding table initial values come from a pretrained semantic encoder (PCA-projected to d_model); the table still trains. Paper §IV-A specifies random initialization, so Table P is not a paper-condition reproduction.',
             '',]
    for table, rows in ROWS.items():
        paper = {'V': PAPER_TABLE_V, 'VI': PAPER_TABLE_VI}.get(table, {})
        lines += [f'## Table {table}', '',
                  '| Configuration | GPU | State | Epoch | P% | R% | F1% | Paper F1% |',
                  '|---|---:|---|---:|---:|---:|---:|---:|']
        for paper_key, key, label in rows:
            if key not in results:
                continue
            r = results[key]
            if 'test_metrics' in r:
                m = r['test_metrics']
                fields = f"{r['best_epoch']} | {100*m['cs_micro_precision']:.2f} | {100*m['cs_micro_recall']:.2f} | {100*m['cs_micro_f1']:.2f}"
            else:
                fields = '- | - | - | -'
            # 扩展实验行没有论文对照值
            ref = f"{paper[paper_key]['f1']:.2f}" if paper_key in paper else 'n/a'
            lines.append(f"| {label} | {r['gpu']} | {r['state']} | {fields} | {ref} |")
        lines.append('')
    (out_root / 'tables.md').write_text('\n'.join(lines) + '\n')
    return results


def run_gpu(gpu, runs, args, out_root):
    for key, cfg in runs:
        run_dir = out_root / key
        run_dir.mkdir(parents=True, exist_ok=True)
        started = now()
        cfg_file = run_dir / 'config.yaml'
        cfg_file.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        cmd = [sys.executable, '-u', str(ROOT / 'scripts/train.py'), '--config', str(cfg_file)]
        if args.max_train_batches is not None:
            cmd += ['--max-train-batches', str(args.max_train_batches)]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
        state = dict(state='running', gpu=gpu, started_at=started, command=cmd)
        try:
            with (run_dir / 'process.log').open('w') as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                state['pid'] = proc.pid
                write_json(run_dir / 'status.json', state)
                print(f'[{now()}] {key}: GPU {gpu}, PID {proc.pid}', flush=True)
                code = proc.wait()
            state.update(state='completed' if code == 0 else 'failed', returncode=code, finished_at=now())
        except Exception:
            state.update(state='failed', error=traceback.format_exc(), finished_at=now())
        write_json(run_dir / 'status.json', state)
        print(f'[{now()}] {key}: {state["state"]}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--table', choices=['V', 'VI', 'P', 'all'], default='all')
    ap.add_argument('--config', default='configs/main/rotowire_main.yaml')
    ap.add_argument('--gpus', nargs='+', default=['0'])
    ap.add_argument('--output-root', default='results/ablation_20261125')
    ap.add_argument('--only', nargs='+', choices=list(ABLATIONS) + ['only_triple'])
    ap.add_argument('--collect-only', action='store_true')
    for name in ['epochs', 'batch-size', 'd-model', 'seed', 'beam-size', 'max-train-batches']:
        ap.add_argument('--' + name, type=int)
    ap.add_argument('--data-root')
    args = ap.parse_args()
    out_root = (ROOT / args.output_root).resolve()
    if args.collect_only:
        collect(out_root)
        return
    if len(args.gpus) != len(set(args.gpus)):
        ap.error('GPU IDs must be unique')
    if args.only:
        keys = list(dict.fromkeys('entity_aware_lg2' if k == 'only_triple' else k for k in args.only))
    elif args.table == 'all':
        # ``all`` 保持原有的 V + VI 语义（6 组）。预训练行是扩展实验，
        # 需要显式 ``--table P`` 或 ``--only pretrained`` 才会运行——
        # 否则历史 baseline 消融的运行时长与表格内容会被静默改变。
        keys = list(dict.fromkeys(k for t in ('V', 'VI') for _, k, _ in ROWS[t]))
    else:
        keys = list(dict.fromkeys(k for _, k, _ in ROWS[args.table]))
    if (out_root / 'manifest.json').exists():
        ap.error('Output already exists; use --collect-only, or choose a fresh --output-root')
    cfg = yaml.safe_load((ROOT / args.config).read_text())
    for name in ['epochs', 'batch_size', 'd_model', 'seed', 'beam_size', 'data_root']:
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    # Keep validation-selected budgets fixed for every ablation.
    cfg.update(max_entities=8, triples_per_entity=5)
    gpu_runs = {gpu: [] for gpu in args.gpus}
    runs = []
    for i, key in enumerate(keys):
        gpu = args.gpus[i % len(args.gpus)]
        one = {**cfg, **ABLATIONS[key], 'output_dir': str(out_root / key)}
        gpu_runs[gpu].append((key, one))
        runs.append(dict(key=key, gpu=gpu, config=one))
    source_files = sorted((ROOT / 'src').rglob('*.py')) + sorted((ROOT / 'scripts').glob('*.py')) + [ROOT / args.config]
    data_root = ROOT / cfg['data_root']
    input_files = sorted(p for p in data_root.rglob('*') if p.is_file())
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in source_files + input_files}
    data_info = {'root': str(data_root), 'loaded_counts': {}, 'physical_rows': {},
                 'policy': 'All nonblank input rows, unchanged labels; split order and duplicates retained.'}
    for field in ('train_split', 'val_split', 'test_split'):
        split = cfg[field]
        source = data_root / split / f'src_{split}.norm.trim.ncp.txt'
        if not source.exists():
            source = data_root / split / 'src.txt'
        lines = source.read_text().splitlines()
        data_info['loaded_counts'][split] = sum(bool(x.strip()) for x in lines)
        data_info['physical_rows'][split] = len(lines)
    if (data_root / 'audit.json').exists():
        data_info['audit_sha256'] = hashlib.sha256((data_root / 'audit.json').read_bytes()).hexdigest()
        data_info['audit'] = json.loads((data_root / 'audit.json').read_text())
    manifest = dict(created_at=now(), supervisor_pid=os.getpid(), runs=runs, data=data_info,
                    git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                    sha256=hashes, python=sys.executable,
                    protocol='triple-only rows bypass entity selection and use a fixed total budget 40; hierarchical rows retain 8x5 budgets',
                    debug_max_train_batches=args.max_train_batches)
    write_json(out_root / 'manifest.json', manifest)
    (out_root / 'source.diff').write_text(subprocess.check_output(['git', 'diff'], cwd=ROOT, text=True))
    snapshot = out_root / 'source_snapshot'
    for p in source_files:
        dest = snapshot / p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    collect(out_root)
    with ThreadPoolExecutor(max_workers=len(gpu_runs)) as executor:
        futures = [executor.submit(run_gpu, gpu, assigned, args, out_root)
                   for gpu, assigned in gpu_runs.items() if assigned]
        for future in as_completed(futures):
            future.result()
            collect(out_root)
    results = collect(out_root)
    print((out_root / 'tables.md').read_text(), flush=True)
    if any(r['state'] != 'completed' for r in results.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
