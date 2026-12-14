"""用同一条真实测试样本 + 同一份权重，对比两种层级解码路径的差异。

设计要点：只切换 planner_mode（解码路径），权重与输入完全相同，
从而干净隔离出「解码路径」这一个变量。

不训练、不改权重，只加载已保存的 checkpoint 做推理。
"""
import sys, argparse
from pathlib import Path

ROOT = Path('/home/pengzegao/KH2/KH')
sys.path.insert(0, str(ROOT / 'src'))

import torch
import yaml
from skh.data.rotowire import load_split
from skh.data.collate import build_vocab, collate, compute_value_buckets
from skh.models.hunter import StructuredKnowledgeHunter


def build_model(cfg, vocab, device):
    model = StructuredKnowledgeHunter(
        vocab_size=len(vocab), d_model=cfg['d_model'], n_layers=cfg['n_layers'],
        n_heads=cfg['n_heads'], dropout=cfg['dropout'], n_fusion=cfg['n_fusion'],
        entity_aware=cfg['entity_aware'], fusion_mode=cfg['fusion_mode'],
        planner_mode=cfg['planner_mode'], max_steps=cfg.get('max_steps', 128),
        n_value_buckets=cfg.get('n_value_buckets', 32),
    ).to(device)
    ck = torch.load(cfg['_ckpt'], map_location=device)
    model.load_state_dict(ck.get('model', ck) if isinstance(ck, dict) else ck)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sample-index', type=int, default=0)
    ap.add_argument('--ckpt', default='results/ablation_v3_20261125/plus_entity')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    root = 'data/rebuild_rotowire_fg_ablation_all_present'
    train = load_split(root, 'train')
    val = load_split(root, 'valid')
    test = load_split(root, 'test')
    # 与 train.py 一致：词表在 train+val+test 上构建（transductive）
    vocab = build_vocab(train + val + test)
    bounds = compute_value_buckets(train + val + test, n_buckets=32)

    d = ROOT / args.ckpt
    base_cfg = yaml.safe_load((d / 'config.yaml').read_text())
    base_cfg['_ckpt'] = d / 'checkpoints' / 'best.pt'
    print(f'权重来源：{d.relative_to(ROOT)}  (planner_mode={base_cfg["planner_mode"]})')

    # 两条路径：同一权重，只改 planner_mode + 对应解码预算
    variants = {
        'constrained  (层级硬约束)': dict(base_cfg, planner_mode='constrained',
                                          max_steps=128, triples_per_entity=5),
        'entity_joint (全局指针+状态注入)': dict(base_cfg, planner_mode='entity_joint',
                                          max_steps=40, triples_per_entity=None),
    }

    sample = test[args.sample_index]
    print('\n' + '=' * 80)
    print(f'测试样本 sample_id={sample.sample_id}')
    print(f'  候选记录（三元组）总数 = {len(sample.triples)}')
    print(f'  GT content plan 三元组数 = {len(sample.gt_triple_idx)}')

    print('\n--- 输入表结构（前 10 行，字段: 实体 | 属性 | 值 | 类型）---')
    for i, t in enumerate(sample.triples[:10]):
        print(f'  record[{i:3d}] = {t.record_str}')

    batch = collate([sample], vocab, bucket_bounds=bounds, n_buckets=32).to(device)
    teids = list(batch.triple_entity_ids.cpu()[0].tolist())

    # 实体 -> 其拥有的三元组（用于展示分组结构）
    from collections import defaultdict
    by_ent = defaultdict(list)
    for i, e in enumerate(teids):
        if e >= 0:
            by_ent[e].append(i)

    results = {}
    for name, cfg in variants.items():
        print('\n' + '=' * 80)
        print(f'路径：{name}')
        print(f'  planner_mode={cfg["planner_mode"]}  triples_per_entity={cfg.get("triples_per_entity")}'
              f'  max_steps={cfg.get("max_steps")}')
        print('=' * 80)
        model = build_model(cfg, vocab, device)
        with torch.no_grad():
            ent_idx, tri_idx = model.decode(
                batch, beam_size=5,
                max_entities=cfg.get('max_entities', 8),
                triples_per_entity=cfg.get('triples_per_entity'),
                max_triple_steps=cfg.get('max_steps', 128),
            )
        ent = [int(x) for x in ent_idx.cpu()[0].tolist() if x >= 0]
        tri = [int(x) for x in tri_idx.cpu()[0].tolist() if x >= 0]
        print(f'  预测三元组数 = {len(tri)}    预测实体数 = {len(ent)}')
        print(f'  预测实体 index = {ent}')
        print(f'  预测三元组 record index = {tri}')
        print('  预测三元组内容（前 10 条，标注所属实体 id）：')
        for k, idx in enumerate(tri[:10]):
            if idx < len(sample.triples):
                print(f'    [{k:2d}] 实体{teids[idx]:2d}  {sample.triples[idx].record_str}')
        gt = set(sample.gt_triple_idx)
        pred = set(tri)
        tp = len(gt & pred)
        p = tp / len(pred) if pred else 0.0
        r = tp / len(gt) if gt else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        print(f'  本样本 CS: P={p*100:.1f}%  R={r*100:.1f}%  F1={f1*100:.1f}%  (TP={tp})')

        # 层级一致性
        mapped = {teids[i] for i in tri if 0 <= i < len(teids) and teids[i] >= 0}
        pe = set(ent)
        ok = len(mapped & pe)
        print(f'  层级一致性 = {ok}/{len(mapped) if mapped else 0}'
              f' = {(ok/len(mapped)*100) if mapped else 0:.1f}%')
        results[name] = dict(tri=tri, ent=ent, tp=tp, npred=len(pred), ngt=len(gt),
                             mapped=mapped, pe=pe)

    print('\n' + '=' * 80)
    print('两条路径输出对照')
    print('=' * 80)
    (na, va), (nb, vb) = list(results.items())
    sa, sb = set(va['tri']), set(vb['tri'])
    print(f'  {na}')
    print(f'    三元组 {va["tri"]}')
    print(f'    实体   {va["ent"]}')
    print(f'  {nb}')
    print(f'    三元组 {vb["tri"]}')
    print(f'    实体   {vb["ent"]}')
    print(f'\n  两条都选              : {sorted(sa & sb)}')
    print(f'  仅 constrained 选    : {sorted(sa - sb)}')
    print(f'  仅 entity_joint 选   : {sorted(sb - sa)}')

    # 关键展示：constrained 不可能选到「预测实体之外」的实体三元组
    print('\n--- 关键机制展示：entity_joint 选中了多少「不在预测实体集合内」的三元组？---')
    for name, v in results.items():
        off = [i for i in v['tri'] if teids[i] >= 0 and teids[i] not in v['pe']]
        print(f'  {name}')
        print(f'    选中三元组共 {len(v["tri"])} 条，其中所属实体不在预测实体集合内的 = {len(off)} 条')
        for i in off[:4]:
            print(f'      record[{i}] 实体{teids[i]:2d}  {sample.triples[i].record_str}')

    # 分组结构
    print('\n--- 该样本的实体分组结构（constrained 下每组最多取 5 条）---')
    for e in sorted(by_ent)[:6]:
        idxs = by_ent[e]
        mark = '' if e in vb['pe'] else '   <- entity_joint 未预测该实体'
        print(f'  实体{e:2d}: 拥有 {len(idxs):3d} 条三元组  (record index 前几个: {idxs[:5]}){mark}')


if __name__ == '__main__':
    main()
