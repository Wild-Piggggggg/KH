"""Seven-stage specification checks: no training loop, optimizer or checkpoints."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'run'))
from skh.models.hunter import StructuredKnowledgeHunter
from skh.data.rotowire import load_split
from skh.data.collate import collate,build_vocab
from skh.losses import MultiTaskLoss,masked_cross_entropy,differentiable_matching_loss
from run_eq11_ablation import ABLATIONS,SUITE
torch.manual_seed(42);torch.set_num_threads(4)
samples=load_split('data/rebuild_rotowire_fg_ablation_all_present','train',limit=2);vocab=build_vocab(samples)
batch=collate(samples,vocab,bucket_bounds={'min':0.,'max':100.})
batch.gt_triples=batch.gt_triples[:,:6];batch.gt_triple_owner=batch.gt_triple_owner[:,:6]
def model(mode):
    return StructuredKnowledgeHunter(len(vocab),d_model=16,n_layers=1,n_heads=2,
        n_fusion=2,dropout=0.,planner_mode=mode,max_steps=6).eval()
def nonzero(module):
    grads=[p.grad for p in module.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads)>0
def no_call(*a,**kw):raise AssertionError('Forbidden scorer/constraint call in A5')
state=model('entity_state_only');p=state.planner
joint=model('entity_joint');joint.load_state_dict(state.state_dict())
with patch.object(p.entity_scorer,'forward',no_call),patch.object(p,'_apply_entity_constraint',no_call),patch.object(p,'_entity_blocks',no_call):
    out=state(batch)
    assert out.entity_logprobs is None and out.entity_indices is None
    loss=masked_cross_entropy(out.triple_logprobs,batch.gt_triples);loss.backward()
    for name in ['entity_decoder','entity_self_attn','entity_self_out','entity_self_norm','entity_to_triple','triple_scorer','triple_decoder']:nonzero(getattr(p,name))
    assert p.entity_init.grad is not None and p.entity_init.grad.abs().sum()>0
    assert all(q.grad is None for q in p.entity_scorer.parameters())
    altered=deepcopy(batch);altered.gt_entities.fill_(-1);altered.gt_triple_owner.fill_(-1);altered.triple_entity_ids.fill_(0)
    assert torch.equal(out.triple_logprobs,state(altered).triple_logprobs)
    for beam in [1,5]:
        e,t=state.decode(batch,beam_size=beam)
        assert e.shape==(2,0), 'A5 must emit no entity predictions, even as a diagnostic'
        e2,t2=state.decode(altered,beam_size=beam,max_entities=1,triples_per_entity=1)
        assert torch.equal(t,t2) and e2.shape==(2,0)
        for b,row in enumerate(t):
            valid=row[row>=0]
            assert valid.unique().numel()==valid.numel()
            assert not batch.triple_pad_mask[b,valid].any()
            assert not torch.isin(valid,batch.hol_positions[b,~batch.entity_pad_mask[b]]).any()
print('PASS A5: no scorer/prediction/GT entity input; entity latent parameters receive Triple Loss gradients; global beam/greedy works')

out_joint=joint(batch)
assert out_joint.entity_logprobs is not None and out_joint.entity_indices is not None
assert out_joint.entity_logprobs.shape[:2]==batch.gt_entities.shape
assert torch.equal(out.triple_logprobs,out_joint.triple_logprobs)
permuted=deepcopy(batch);permuted.gt_entities=permuted.gt_entities.flip(1)
changed=joint(permuted)
assert torch.equal(changed.triple_logprobs,out_joint.triple_logprobs)
assert torch.equal(changed.entity_logprobs,out_joint.entity_logprobs)
for beam in [1,5]:
    es,ts=state.decode(batch,beam_size=beam)
    ej,tj=joint.decode(batch,beam_size=beam,max_entities=3)
    assert torch.equal(ts,tj), 'Adding auxiliary prediction head must not change state or triples'
    assert ej.shape[1]==3
    for row in ej:
        valid=row[row>=0];assert valid.numel()==valid.unique().numel()
    _,tj2=joint.decode(permuted,beam_size=beam,max_entities=1)
    assert torch.equal(tj,tj2), 'Entity output cap must not change shared latent state'
print('PASS A6/A7: entity prediction head enabled; same latent/triple paths as A5; GT values and entity output cap never feed state')

# Exact train/greedy recurrence agreement with self-generated triple targets.
hh=torch.randn(2,7,16);hol=torch.tensor([[0,3],[0,0]])
epad=torch.tensor([[False,False],[False,True]]);tpad=torch.tensor([[False]*7,[False]*3+[True]*4])
latent,_=p._entity_latent_state(hh,hol,epad,False)
single,_=p._entity_latent_state(hh[1:2],hol[1:2],epad[1:2],False)
assert torch.allclose(latent[1:2],single,atol=1e-6)
seen=[];hook=p.triple_scorer.register_forward_pre_hook(lambda m,args:seen.append(args[1].detach().clone()))
_,tokens=p.decode_entity_latent(hh,hol,epad,tpad,beam_size=1,max_steps=2)
hook.remove()
teacher=[];hook=p.triple_scorer.register_forward_pre_hook(lambda m,args:teacher.append(args[1].detach().clone()))
p.forward_entity_latent(hh,hol,epad,tpad,None,tokens)
hook.remove()
assert all(torch.allclose(a,b,atol=1e-6) for a,b in zip(seen,teacher))
for beam in [1,5]:
    e,t=p.decode_entity_latent(hh,hol,epad,tpad,beam_size=beam,max_steps=10)
    assert e.shape==(2,0) and set(t[0].tolist())=={1,2,4,5,6} and set(t[1].tolist())=={-1,1,2}
print('PASS latent state: input-derived per-sample step count/padding; train and greedy share Eq.11 recurrence; beam unequal pools exhaust safely')

for which in ['entity','matching']:
    joint.zero_grad(set_to_none=True);o=joint(batch)
    loss=(masked_cross_entropy(o.entity_logprobs,batch.gt_entities) if which=='entity' else
          differentiable_matching_loss(o.triple_logprobs,o.entity_logprobs,batch.triple_entity_ids,
              batch.num_entities,batch.gt_triple_owner,batch.gt_entities,batch.gt_triples))
    assert torch.isfinite(loss);loss.backward();nonzero(joint.planner.entity_scorer)
    if which=='matching':nonzero(joint.planner.triple_scorer)
    print('PASS auxiliary objective gradients:',which)

assert SUITE=='ablation_v3_sum_state_only' and len(ABLATIONS)==7
for key,cfg in ABLATIONS.items():
    m=StructuredKnowledgeHunter(len(vocab),d_model=16,n_layers=1,n_heads=2,dropout=0.,max_steps=6,
        **{k:v for k,v in cfg.items() if k in ['entity_aware','n_fusion','planner_mode']}).eval()
    o=m(batch)
    loss,_=MultiTaskLoss(w_entity=cfg['w_entity'],w_matching=cfg['w_matching'])(
        entity_logprobs=o.entity_logprobs,triple_logprobs=o.triple_logprobs,
        entity_indices=o.entity_indices,triple_indices=o.triple_indices,
        gt_entities=batch.gt_entities,gt_triples=batch.gt_triples,
        triple_entity_ids=batch.triple_entity_ids,num_entities=batch.num_entities,
        gt_triple_owner=batch.gt_triple_owner)
    assert torch.isfinite(loss);loss.backward();nonzero(m.planner.triple_scorer)
    print('PASS seven-group forward/backward:',key)
print('All v3 specification checks passed; no optimizer step, training or checkpoint.')
