"""Triple-only ablation must never use an entity selector, even indirectly."""
import sys
from pathlib import Path
from unittest.mock import patch
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from skh.models.hunter import StructuredKnowledgeHunter
from skh.data.rotowire import load_split
from skh.data.collate import build_vocab, collate
from skh.losses import MultiTaskLoss

torch.set_num_threads(4)
torch.manual_seed(42)
samples=load_split('data/rebuild_rotowire_fg_ablation_all_present','train',limit=2)
vocab=build_vocab(samples)
batch=collate(samples,vocab,bucket_bounds={'min':0.,'max':100.})
model=StructuredKnowledgeHunter(len(vocab),d_model=32,n_layers=1,n_heads=2,
    n_fusion=2,dropout=0.,planner_mode='triple_only',max_steps=40).eval()
p=model.planner

def forbidden(*args,**kwargs):
    raise AssertionError('entity selector/state/constraint must not participate in triple_only')

with patch.object(p,'build_entity_pool',forbidden), \
     patch.object(p,'_decode_entity_sequence',forbidden), \
     patch.object(p,'_apply_entity_constraint',forbidden), \
     patch.object(p,'_entity_blocks',forbidden), \
     patch.object(p.entity_scorer,'forward',forbidden), \
     patch.object(p.entity_decoder,'forward',forbidden), \
     patch.object(p.entity_to_triple,'forward',forbidden):
    out=model(batch)
    assert out.entity_logprobs is None and out.entity_indices is None
    loss,_=MultiTaskLoss(w_entity=0.,w_matching=0.)(
        entity_logprobs=out.entity_logprobs,triple_logprobs=out.triple_logprobs,
        entity_indices=out.entity_indices,triple_indices=out.triple_indices,
        gt_entities=batch.gt_entities,gt_triples=batch.gt_triples,
        triple_entity_ids=batch.triple_entity_ids,num_entities=batch.num_entities,
        gt_triple_owner=batch.gt_triple_owner)
    assert torch.isfinite(loss)
    loss.backward()
    for name,param in p.named_parameters():
        if name.startswith('entity_'):
            assert param.grad is None, name
    for name in ['triple_scorer','triple_decoder']:
        grads=[q.grad for q in getattr(p,name).parameters() if q.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads)>0
    print('PASS: triple loss trains triple scorer/decoder; entity modules are not invoked and get no gradients')
    # Alter all entity-specific parameters, labels, and triple owner mappings.
    # Encoder's structural entity IDs remain intact, as required by Table V.
    expected=out.triple_logprobs.detach().clone()
    for name,param in p.named_parameters():
        if name.startswith('entity_'):
            with torch.no_grad(): param.normal_(100.,10.)
    batch.gt_entities.fill_(-1)
    batch.gt_triple_owner.fill_(-1)
    changed=model(batch)
    assert torch.equal(expected,changed.triple_logprobs)
    assert torch.all(changed.triple_logprobs.exp().sum(-1).isclose(torch.tensor(1.),atol=1e-5))
    print('PASS: triple probabilities independent of entity parameters and entity GT labels')
    decoded={}
    for beam in [1,5]:
        ent,tri=model.decode(batch,beam_size=beam,max_entities=1,triples_per_entity=1)
        assert tri.shape==(2,40),tri.shape
        for b,row in enumerate(tri):
            selected=row[row>=0]
            assert selected.numel()==40 and selected.unique().numel()==40
            assert not batch.triple_pad_mask[b,selected].any()
            hol=batch.hol_positions[b,~batch.entity_pad_mask[b]]
            assert not torch.isin(selected,hol).any()
            owners=batch.triple_entity_ids[b,selected].unique()
            assert torch.equal(ent[b,ent[b]>=0],owners)
        decoded[beam]=tri.clone()
    # Entity parameters must not affect inference either.
    with torch.no_grad(): p.entity_init.fill_(-1000.)
    assert torch.equal(decoded[1],model.decode(batch,beam_size=1)[1])
    assert torch.equal(decoded[5],model.decode(batch,beam_size=5)[1])
    print('PASS: greedy and beam emit 40 unique actual triples globally; entity budgets and states have no effect')

# Tiny unequal candidate pools: finished samples must use -1 padding,
# avoid all-masked NaNs, and never reselect or emit HOL positions.
h=torch.randn(2,7,32)
hol=torch.tensor([[0,3],[0,0]])
epad=torch.tensor([[False,False],[False,True]])
tpad=torch.tensor([[False]*7,[False]*3+[True]*4])
for beam in [1,5]:
    tri=p.decode_triple_only(h,hol,epad,tpad,beam_size=beam,max_steps=10)
    assert set(tri[0].tolist())=={1,2,4,5,6}
    assert set(tri[1].tolist())=={-1,1,2}
    assert (tri[1]>=0).sum()==2
print('PASS: exhausted unequal pools terminate with padding and no repeated/HOL candidates')
