"""Regression tests for meaningful Table V/VI contrasts and matching gradients."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import torch
from skh.models.encoder import LocalGlobalEncoder, build_local_mask, build_global_mask
from skh.losses import differentiable_matching_loss, masked_cross_entropy, MultiTaskLoss
from skh.models.hunter import StructuredKnowledgeHunter
from skh.data.rotowire import load_split
from skh.data.collate import build_vocab, collate

torch.manual_seed(42)
torch.set_num_threads(4)
# Matched weights and zero dropout: the old test's independently initialized
# models could differ even when entity-aware was ignored.
plain = LocalGlobalEncoder(d_model=16, n_layers=1, n_heads=2, dropout=0., n_fusion=0, entity_aware=False).eval()
local = LocalGlobalEncoder(d_model=16, n_layers=1, n_heads=2, dropout=0., n_fusion=0, entity_aware=True).eval()
local.load_state_dict(plain.state_dict())
h = torch.randn(1, 6, 16)
ids = torch.tensor([[0, 0, 0, 1, 1, 1]])
pad = torch.zeros(1, 6, dtype=torch.bool)
perturbed = h.clone()
perturbed[:, 3:] += torch.randn_like(perturbed[:, 3:]) * 3
with torch.no_grad():
    local_mask = build_local_mask(ids, pad, n_heads=2)
    a = local.local_encoder(h, mask=local_mask, src_key_padding_mask=pad)
    b = local.local_encoder(perturbed, mask=local_mask, src_key_padding_mask=pad)
    assert torch.allclose(a[:, :3], b[:, :3], atol=1e-6), 'LOCAL branch must block cross-entity influence'
    a, b = local(h, ids, pad), local(perturbed, ids, pad)
    assert not torch.allclose(a[:, :3], b[:, :3], atol=1e-6), 'A2 must retain GLOBAL cross-entity information'
    assert not torch.allclose(local(h, ids, pad), plain(h, ids, pad), atol=1e-6), 'A2 must add meaningful local entity structure' 
    a, b = plain(h, ids, pad), plain(perturbed, ids, pad)
    assert not torch.allclose(a[:, :3], b[:, :3], atol=1e-6), 'plain must allow global influence'
    pad[:, 4:] = True
    ids[:, 4:] = -1
    for enc in [plain, local]:
        output = enc(h, ids, pad)
        assert torch.isfinite(output).all(), 'padding must remain finite in eval fastpath'
        assert output[:, 4:].eq(0).all()
print('PASS: A2 retains Global and adds Local; local branch isolation and output padding remain correct')

# Pad targets may gather a masked candidate (-inf). Multiplying by zero would
# yield NaN, while masking must remove them from the CE reduction.
logits = torch.tensor([[[0., -float('inf')], [-float('inf'), 0.]]], requires_grad=True)
loss = masked_cross_entropy(logits.log_softmax(-1), torch.tensor([[0, -1]]))
assert torch.isfinite(loss)
loss.backward()
assert torch.isfinite(logits.grad).all()
print('PASS: padded cross-entropy has finite value and gradients')

# End-to-end: Eq.14 must change gradients on actual training data even though
# teacher forcing consumes GT inputs. Check the loss alone, not the total CE.
samples = load_split('data/rebuild_rotowire_fg_ablation_all_present', 'train', limit=2)
batch = collate(samples, build_vocab(samples), bucket_bounds={'min': 0., 'max': 100.})
model = StructuredKnowledgeHunter(vocab_size=len(build_vocab(samples)), d_model=32,
                                  n_layers=1, n_heads=2, dropout=0., n_fusion=2)
assert torch.equal(batch.num_entities, (~batch.entity_pad_mask).sum(-1))
out = model(batch)
lm = differentiable_matching_loss(out.triple_logprobs, out.entity_logprobs,
    batch.triple_entity_ids, batch.num_entities, batch.gt_triple_owner,
    batch.gt_entities, batch.gt_triples)
assert lm.requires_grad and torch.isfinite(lm)
lm.backward()
grads = [p.grad for p in model.planner.entity_scorer.parameters() if p.grad is not None]
assert grads and all(torch.isfinite(g).all() for g in grads)
assert sum(g.abs().sum() for g in grads) > 0, 'matching loss must train the entity pointer'
assert not torch.equal(out.entity_indices, batch.gt_entities), 'reported predictions cannot just be teacher-forcing labels'
print(f'PASS: real-data matching loss = {lm.item():.6f}; entity pointer receives nonzero finite gradients')

# A zero matching weight must actually remove it from the objective.
kwargs = dict(entity_logprobs=out.entity_logprobs, triple_logprobs=out.triple_logprobs,
              entity_indices=out.entity_indices, triple_indices=out.triple_indices,
              gt_entities=batch.gt_entities, gt_triples=batch.gt_triples,
              triple_entity_ids=batch.triple_entity_ids, num_entities=batch.num_entities,
              gt_triple_owner=batch.gt_triple_owner)
base, _ = MultiTaskLoss(w_matching=0.)(**kwargs)
full, parts = MultiTaskLoss(w_matching=1.)(**kwargs)
assert torch.allclose(full - base, parts['L_m'], atol=1e-6)
print('PASS: matching on/off changes the training objective by L_m')
