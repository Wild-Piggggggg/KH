"""A2 must add Local to Global. Functional/gradient checks only, no optimizer."""
from pathlib import Path
import sys
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from skh.models.encoder import LocalGlobalEncoder,build_local_mask,build_global_mask
from skh.models.hunter import StructuredKnowledgeHunter
from skh.data.rotowire import load_split
from skh.data.collate import build_vocab,collate
from skh.losses import masked_cross_entropy

torch.manual_seed(42)
torch.set_num_threads(4)
plain=LocalGlobalEncoder(d_model=16,n_layers=1,n_heads=2,dropout=0.,n_fusion=0,entity_aware=False).eval()
aware=LocalGlobalEncoder(d_model=16,n_layers=1,n_heads=2,dropout=0.,n_fusion=0,entity_aware=True).eval()
aware.load_state_dict(plain.state_dict())
h=torch.randn(2,7,16)
ids=torch.tensor([[0,0,0,1,1,1,1],[0,0,1,1,-1,-1,-1]])
pad=ids<0
lm=build_local_mask(ids,pad,n_heads=2)
gm=build_global_mask(pad,h.shape[1],h.device,n_heads=2)
with torch.no_grad():
    local=aware.local_encoder(h,mask=lm,src_key_padding_mask=pad)
    glob=aware.global_encoder(h,mask=gm,src_key_padding_mask=pad)
    actual=aware(h,ids,pad)
    expected=(local+glob).masked_fill(pad.unsqueeze(-1),0.)
    assert torch.allclose(actual,expected,atol=1e-6)
    assert torch.isfinite(actual).all() and actual[pad].eq(0).all()
    assert not torch.allclose(actual,local.masked_fill(pad.unsqueeze(-1),0.),atol=1e-6)
    assert not torch.allclose(actual,glob.masked_fill(pad.unsqueeze(-1),0.),atol=1e-6)
    with patch.object(plain.local_encoder,'forward',side_effect=AssertionError('A1 must not execute Local')):
        assert torch.allclose(plain(h,ids,pad),glob.masked_fill(pad.unsqueeze(-1),0.),atol=1e-6)
print('PASS: A1 is Global only; A2 contains both branch outputs; direct sum, padding and dimensions are correct')

with torch.no_grad():
    baseline=aware(h,ids,pad)
    orig=aware.global_encoder.layers[0].linear2.bias.clone()
    aware.global_encoder.layers[0].linear2.bias.add_(torch.linspace(-1,1,16))
    assert not torch.allclose(baseline,aware(h,ids,pad),atol=1e-6)
    aware.global_encoder.layers[0].linear2.bias.copy_(orig)
    orig=aware.local_encoder.layers[0].linear2.bias.clone()
    aware.local_encoder.layers[0].linear2.bias.add_(torch.linspace(-1,1,16))
    assert not torch.allclose(baseline,aware(h,ids,pad),atol=1e-6)
    aware.local_encoder.layers[0].linear2.bias.copy_(orig)
print('PASS: changing either branch changes the A2 output')

samples=load_split('data/rebuild_rotowire_fg_ablation_all_present','train',limit=2)
vocab=build_vocab(samples)
batch=collate(samples,vocab,bucket_bounds={'min':0.,'max':100.})
model=StructuredKnowledgeHunter(len(vocab),d_model=16,n_layers=1,n_heads=2,n_fusion=0,
    entity_aware=True,planner_mode='triple_only',dropout=0.,max_steps=8).eval()
out=model(batch)
loss=masked_cross_entropy(out.triple_logprobs[:,:8],batch.gt_triples[:,:8])
assert torch.isfinite(loss)
loss.backward()
for name in ['local_encoder','global_encoder']:
    grads=[p.grad for p in getattr(model.encoder,name).parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads)>0,name
assert len(model.encoder.fusions)==0
print('PASS: actual Triple Loss trains BOTH Local and Global in A2 without an LG gate or optimizer steps')
