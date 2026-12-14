"""Read-only CPU functional/gradient checks. NO optimizer steps or training loop."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'run'))
from skh.models.hunter import StructuredKnowledgeHunter
from skh.data.rotowire import load_split
from skh.data.collate import collate,build_vocab
from skh.losses import MultiTaskLoss,masked_cross_entropy,differentiable_matching_loss
from run_eq11_ablation import ABLATIONS

torch.set_num_threads(4)
torch.manual_seed(42)
samples=load_split('data/rebuild_rotowire_fg_ablation_all_present','train',limit=2)
vocab=build_vocab(samples)
batch=collate(samples,vocab,bucket_bounds={'min':0.,'max':100.})
batch.gt_triples=batch.gt_triples[:,:8]
batch.gt_triple_owner=batch.gt_triple_owner[:,:8]

def model(mode):
    return StructuredKnowledgeHunter(len(vocab),d_model=16,n_layers=1,n_heads=2,
        n_fusion=2,dropout=0.,planner_mode=mode,max_steps=8).eval()

def magnitude(module):
    grads=[p.grad for p in module.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    return sum(g.abs().sum().item() for g in grads)

m=model('eq11_global'); p=m.planner
def forbidden(*args,**kwargs):raise AssertionError('No hard entity constraints in Eq.11 suite')
with patch.object(p,'_apply_entity_constraint',forbidden),patch.object(p,'_entity_blocks',forbidden):
    out=m(batch)
    kwargs=dict(entity_logprobs=out.entity_logprobs,triple_logprobs=out.triple_logprobs,
        entity_indices=out.entity_indices,triple_indices=out.triple_indices,
        gt_entities=batch.gt_entities,gt_triples=batch.gt_triples,
        triple_entity_ids=batch.triple_entity_ids,num_entities=batch.num_entities,
        gt_triple_owner=batch.gt_triple_owner)
    loss,parts=MultiTaskLoss(w_entity=0.,w_matching=0.)(**kwargs)
    assert torch.allclose(loss,masked_cross_entropy(out.triple_logprobs,batch.gt_triples))
    loss.backward()
    for name in ['entity_decoder','entity_to_triple','entity_self_attn','entity_self_out','entity_self_norm','triple_decoder','triple_scorer']:
        assert magnitude(getattr(p,name))>0,name
    assert p.entity_init.grad is not None and p.entity_init.grad.abs().sum()>0
    assert all(q.grad is None for q in p.entity_scorer.parameters())
    print('PASS: L_k alone indirectly trains entity pool/decoder/init/projection; scorer remains disconnected as documented')
    h=m.encode(batch.entity_ids,batch.attr_ids,batch.value_ids,batch.type_ids,
        batch.bucket_ids,batch.struct_entity_ids,batch.triple_pad_mask).detach()
    state=torch.randn(2,1,16)
    expected=p._forward_global_triples(h,batch.hol_positions,batch.entity_pad_mask,
        batch.triple_pad_mask,batch.gt_triples,entity_state=state).triple_logprobs
    with torch.no_grad():
        p.entity_to_triple.bias.add_(torch.linspace(-1,1,16))
    changed=p._forward_global_triples(h,batch.hol_positions,batch.entity_pad_mask,
        batch.triple_pad_mask,batch.gt_triples,entity_state=state).triple_logprobs
    mask=torch.isfinite(expected)&torch.isfinite(changed)
    assert not torch.allclose(expected[mask],changed[mask])
    print('PASS: changing Eq.11 projection changes triple probabilities with identical encoder memory')
    for beam in [1,5]:
        seen=[]
        hook=p.triple_scorer.register_forward_pre_hook(lambda module,args:seen.append(args[1].detach().clone()))
        ent,tri=m.decode(batch,beam_size=beam,max_entities=3)
        hook.remove()
        assert len(seen)==8
        # Same projected entity increment is applied before the first score, including beam=5.
        em,ep=p.build_entity_pool(h,batch.hol_positions,batch.entity_pad_mask)
        assert all(q.unique().numel()==q.numel() for row in ent for q in [row[row>=0]])
        assert not torch.allclose(seen[0],p.triple_init[:,0].expand_as(seen[0]))
        altered=deepcopy(batch)
        altered.gt_entities.fill_(-1);altered.gt_triples.fill_(-1)
        altered.gt_triple_owner.fill_(-1);altered.triple_entity_ids.fill_(0)
        e2,t2=m.decode(altered,beam_size=beam,max_entities=3,triples_per_entity=1)
        assert torch.equal(ent,e2) and torch.equal(tri,t2)
        for b,row in enumerate(tri):
            selected=row[row>=0]
            assert selected.unique().numel()==selected.numel()
            assert not batch.triple_pad_mask[b,selected].any()
            assert not torch.isin(selected,batch.hol_positions[b,~batch.entity_pad_mask[b]]).any()
        print(f'PASS: beam={beam} uses entity state and global candidates; inference independent of GT/owner mapping/per-entity cap')

# Exact recurrence agreement when teacher forcing follows greedy's own tokens.
tiny_h=torch.randn(2,7,16)
hol=torch.tensor([[0,3],[0,0]])
epad=torch.tensor([[False,False],[False,True]])
tpad=torch.tensor([[False]*7,[False]*3+[True]*4])
fixed_state=torch.randn(2,1,16)
seen=[]
hook=p.triple_scorer.register_forward_pre_hook(lambda module,args:seen.append(args[1].detach().clone()))
tokens=p._decode_global_triples(tiny_h,hol,epad,tpad,beam_size=1,max_steps=2,entity_state=fixed_state)
hook.remove()
training_states=[]
hook=p.triple_scorer.register_forward_pre_hook(lambda module,args:training_states.append(args[1].detach().clone()))
p._forward_global_triples(tiny_h,hol,epad,tpad,tokens,entity_state=fixed_state)
hook.remove()
assert all(torch.allclose(a,b,atol=1e-6) for a,b in zip(seen,training_states))
for beam in [1,5]:
    tri=p._decode_global_triples(tiny_h,hol,epad,tpad,beam_size=beam,max_steps=10,entity_state=fixed_state)
    assert set(tri[0].tolist())=={1,2,4,5,6}
    assert set(tri[1].tolist())=={-1,1,2}
    ent,_=p.decode_eq11_global(tiny_h,hol,epad,tpad,beam_size=beam,max_steps=2,max_entities=8)
    assert set(ent[0].tolist())=={0,1} and ent[1].tolist()==[0,-1]
print('PASS: train/greedy Eq.11 recurrence agrees; unequal triple/entity pools exhaust safely without duplicates')

# Teacher-forced entity padding must not alter state for a shorter sample.
single=p.forward_eq11_global(tiny_h[:1],hol[:1],epad[:1],tpad[:1],torch.tensor([[0]]),torch.tensor([[1,2]]))
padded=p.forward_eq11_global(tiny_h[:1],hol[:1],epad[:1],tpad[:1],torch.tensor([[0,-1,-1]]),torch.tensor([[1,2]]))
assert torch.equal(single.triple_logprobs,padded.triple_logprobs)
print('PASS: padding entity teacher-forcing steps does not change triple probabilities')

# Both auxiliary losses make the documented scorer gradient appear.
for auxiliary in ['entity','matching']:
    m.zero_grad(set_to_none=True)
    out=m(batch)
    loss=(masked_cross_entropy(out.entity_logprobs,batch.gt_entities) if auxiliary=='entity' else
          differentiable_matching_loss(out.triple_logprobs,out.entity_logprobs,batch.triple_entity_ids,
              batch.num_entities,batch.gt_triple_owner,batch.gt_entities,batch.gt_triples))
    assert torch.isfinite(loss)
    loss.backward()
    assert magnitude(p.entity_scorer)>0
    if auxiliary=='matching':
        assert magnitude(p.triple_scorer)>0, 'Global candidate matching should also train triple scores'
    print(f'PASS: {auxiliary} loss supplies nonzero finite entity scorer gradients')

# Seven configurations, finite forwards and backward graphs; no optimizer step.
assert len(ABLATIONS)==7
for key,cfg in ABLATIONS.items():
    checked=StructuredKnowledgeHunter(len(vocab),d_model=16,n_layers=1,n_heads=2,dropout=0.,max_steps=8,
        **{k:v for k,v in cfg.items() if k in ['entity_aware','n_fusion','planner_mode']}).eval()
    out=checked(batch)
    loss,_=MultiTaskLoss(w_entity=cfg['w_entity'],w_matching=cfg['w_matching'])(
        entity_logprobs=out.entity_logprobs,triple_logprobs=out.triple_logprobs,
        entity_indices=out.entity_indices,triple_indices=out.triple_indices,
        gt_entities=batch.gt_entities,gt_triples=batch.gt_triples,
        triple_entity_ids=batch.triple_entity_ids,num_entities=batch.num_entities,
        gt_triple_owner=batch.gt_triple_owner)
    assert torch.isfinite(loss),key
    loss.backward()
    assert magnitude(checked.planner.triple_scorer)>0
    print('PASS: seven-run configuration forward/backward:',key)
print('All Eq.11 checks passed. No optimizer steps, training runs, or checkpoints were created.')
