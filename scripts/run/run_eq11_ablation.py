"""Seven-run Eq.11 ablation suite. Default: prepare review files; NO training.

After explicit user approval, rerun with --launch to train. Historical
run_ablation.py and its completed results remain separate from this suite.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_ablation import now, run_gpu, write_json

ROOT = Path(__file__).resolve().parents[2]
SUITE = 'ablation_v3_sum_state_only'
ABLATIONS = {
    'plain': dict(entity_aware=False, n_fusion=0, planner_mode='triple_only', w_entity=0., w_matching=0.),
    'entity_aware': dict(entity_aware=True, n_fusion=0, planner_mode='triple_only', w_entity=0., w_matching=0.),
    'entity_aware_lg1': dict(entity_aware=True, n_fusion=1, planner_mode='triple_only', w_entity=0., w_matching=0.),
    'entity_aware_lg2': dict(entity_aware=True, n_fusion=2, planner_mode='triple_only', w_entity=0., w_matching=0.),
    'entity_state': dict(entity_aware=True, n_fusion=2, planner_mode='entity_state_only', w_entity=0., w_matching=0.),
    'plus_entity': dict(entity_aware=True, n_fusion=2, planner_mode='entity_joint', w_entity=1., w_matching=0.),
    'plus_matching': dict(entity_aware=True, n_fusion=2, planner_mode='entity_joint', w_entity=1., w_matching=1.),
}
LABELS = {
    'plain': 'A1 Plain + Triple', 'entity_aware': 'A2 + Entity-Aware',
    'entity_aware_lg1': 'A3 + 1 LG', 'entity_aware_lg2': 'A4 + 2 LG (pure triple)',
    'entity_state': 'A5 Entity decoder state only (no E prediction)', 'plus_entity': 'A6 + Entity Loss',
    'plus_matching': 'A7 + Matching Loss (full Fig.2 model)',
}
PROTOCOL = {
    'triple_candidates': 'Global actual triples in ALL seven runs; exclude HOL/padding, no entity-owner hard filtering.',
    'triple_budget': 40, 'entity_decode_budget': 8, 'triples_per_entity': None,
    'state_injection': 'A5-A7 add W(s_e_final) before EVERY triple score in train, greedy and beam.',
    'entity_training': 'A5-A7 share label-free entity decoder state updates. No GT entity or selected-entity feedback into states. A5 never calls scorer.',
    'indirect_gradient': 'L_k trains entity pool/decoder/init/projection, not the entity scorer under discrete teacher forcing.',
    'direct_gradient': 'A6 adds L_e to train entity scorer; A7 also adds the existing differentiable grouped L_m.',
    'entity_inference': 'State steps = input entity count per sample; freeze padding. A5 outputs no entities. A6/A7 auxiliary scorer predicts at most 8 without replacement; no feedback or candidate routing.',
    'validation': 'beam=1; select checkpoint by validation CS F1.',
    'final_test': 'beam=5; no test-dependent parameter tuning.',
    'encoder': 'A1: Global only. A2: Global + Local, direct H=L+G, no scaling or LG gate. A3-A7: both encoders + existing 1/2 LG gates.',
    'no_lg_merge': 'Direct elementwise sum H=L+G, as explicitly specified by the user; no scaling or parameters.',
    'reference': 'New project ablation design, not a claim that these seven rows are the original paper tables.',
}

def collect(output):
    manifest = json.loads((output/'manifest.json').read_text())
    results = {}
    for run in manifest['runs']:
        path = output/run['key']
        state = json.loads((path/'status.json').read_text()) if (path/'status.json').exists() else {'state':'pending'}
        result = {'key':run['key'], 'gpu':run['gpu'], **state}
        summary_path = path/'tables/summary.json'
        if state['state'] == 'completed' and summary_path.exists():
            summary = json.loads(summary_path.read_text())
            result.update(best_epoch=summary['best_epoch'], best_val_cs_f1=summary['best_val_cs_f1'], test_metrics=summary['test_metrics'])
        results[run['key']] = result
    write_json(output/'summary.json', results)
    lines = ['# Eq.11 seven-run ablation', '', f'Suite: {SUITE}', '',
             '| Run | Mode | Eq.11 | Entity / Matching weights | State | Best epoch | Test P% | R% | F1% |',
             '|---|---|---|---|---|---:|---:|---:|---:|']
    for run in manifest['runs']:
        key, cfg = run['key'], run['config']
        r = results[key]
        metrics = r.get('test_metrics')
        fields = (f"{r['best_epoch']} | {100*metrics['cs_micro_precision']:.2f} | {100*metrics['cs_micro_recall']:.2f} | {100*metrics['cs_micro_f1']:.2f}"
                  if metrics else '- | - | - | -')
        lines.append(f"| {LABELS[key]} | {cfg['planner_mode']} | {'on' if cfg['planner_mode'] in ('entity_state_only','entity_joint') else 'off'} | {cfg['w_entity']}/{cfg['w_matching']} | {r['state']} | {fields} |")
    lines += ['', '## Protocol', ''] + [f'- {k}: {v}' for k,v in manifest['protocol'].items()]
    (output/'tables.md').write_text('\n'.join(lines)+'\n')
    return results

def prepare(args):
    output = (ROOT/args.output_root).resolve()
    if (output/'manifest.json').exists():
        raise ValueError('Training manifest already exists. Use --collect-only or a fresh output-root.')
    base = yaml.safe_load((ROOT/args.config).read_text())
    keys = args.only or list(ABLATIONS)
    runs=[]
    for i,key in enumerate(keys):
        cfg = {**base, **ABLATIONS[key], 'w_triple':1., 'max_steps':40,
               'max_entities':8, 'triples_per_entity':None, 'beam_size':5,
               'output_dir':str(output/key)}
        runs.append({'key':key, 'gpu':args.gpus[i%len(args.gpus)], 'config':cfg})
    sources = sorted((ROOT/'src').rglob('*.py')) + sorted((ROOT/'scripts').glob('*.py')) + [ROOT/args.config, ROOT/'EQ11_ABLATION.md']
    data_root = (ROOT/base['data_root']).resolve()
    counts={}
    for field in ['train_split','val_split','test_split']:
        split=base[field]
        candidate=data_root/split/f'src_{split}.norm.trim.ncp.txt'
        if not candidate.exists(): candidate=data_root/split/'src.txt'
        counts[split]=sum(bool(line.strip()) for line in candidate.read_text().splitlines())
    input_files=sorted(p for p in data_root.rglob('*') if p.is_file())
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources+input_files}
    plan={'suite':SUITE, 'state':'ready_for_user_review', 'training_started':False,
          'created_at':now(), 'runs':runs, 'protocol':PROTOCOL,
          'data':{'root':str(data_root),'loaded_counts':counts}, 'sha256':hashes,
          'python':sys.executable,
          'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'review_manifest.json',plan)
    for run in runs:
        dest=output/run['key']
        dest.mkdir(exist_ok=True)
        (dest/'config.yaml').write_text(yaml.safe_dump(run['config'],sort_keys=False))
    for source in sources:
        dest=output/'review_source_snapshot'/source.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(source.read_bytes())
    return output,plan

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',default='configs/legacy/rotowire_eq11_review.yaml')
    ap.add_argument('--output-root',default='results/ablation_eq11_review_20261125')
    ap.add_argument('--gpus',nargs='+',default=['0','1','2','3','4','5','6'])
    ap.add_argument('--only',nargs='+',choices=list(ABLATIONS))
    ap.add_argument('--prepare-only','--dry-run',action='store_true',help='Prepare review files only (also the default).')
    ap.add_argument('--launch',action='store_true',help='Start training; use only AFTER explicit user approval.')
    ap.add_argument('--collect-only',action='store_true')
    args=ap.parse_args()
    if len(args.gpus)!=len(set(args.gpus)):ap.error('GPU IDs must be unique')
    if args.launch and (args.prepare_only or args.collect_only):ap.error('--launch conflicts with review/collection mode')
    if args.collect_only:
        collect((ROOT/args.output_root).resolve())
        return
    output,plan=prepare(args)
    print(json.dumps({'output':str(output),'state':plan['state'],'runs':len(plan['runs']),
                      'loaded_counts':plan['data']['loaded_counts'],'training_started':False},indent=2),flush=True)
    if not args.launch:
        print('Review only: no subprocess, optimizer step, checkpoint or training run was started.',flush=True)
        return
    # The CLI launch path is intentionally separate from the default review path.
    plan.update(state='launched',training_started=True)
    write_json(output/'manifest.json',plan)
    (output/'source.diff').write_text(subprocess.check_output(['git','diff'],cwd=ROOT,text=True))
    for source in (output/'review_source_snapshot').rglob('*'):
        if source.is_file():
            dest=output/'source_snapshot'/source.relative_to(output/'review_source_snapshot')
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(source.read_bytes())
    args.max_train_batches=None
    assigned={gpu:[] for gpu in args.gpus}
    for run in plan['runs']:assigned[run['gpu']].append((run['key'],run['config']))
    collect(output)
    with ThreadPoolExecutor(max_workers=len(assigned)) as pool:
        futures=[pool.submit(run_gpu,gpu,runs,args,output) for gpu,runs in assigned.items() if runs]
        for future in as_completed(futures):
            future.result()
            collect(output)
    results=collect(output)
    if any(r['state']!='completed' for r in results.values()):raise SystemExit(1)

if __name__=='__main__':main()
