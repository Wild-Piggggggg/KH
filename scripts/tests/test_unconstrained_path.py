"""unconstrained must decode triples on the GLOBAL pointer, entity is auxiliary.

The planner docstring defines ``unconstrained`` as "triples selected over the
full pool; Eq.14 then penalises triples that do not belong to the selected
entity". Inference used to route through the grouped ``_emit_entity_triples``
path, which silently made ``unconstrained`` identical to ``constrained`` at test
time. These checks pin the intended semantics:

1. Decoding never calls the entity-grouping helpers.
2. Entity labels/owners do not change the triple output.
3. Triple output is not bounded by ``selected entities x triples_per_entity``.
"""
import sys
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from skh.models.hunter import StructuredKnowledgeHunter
from skh.data.rotowire import load_split
from skh.data.collate import build_vocab, collate

torch.set_num_threads(4)
torch.manual_seed(42)
samples = load_split('data/rebuild_rotowire_fg_ablation_all_present', 'train', limit=2)
vocab = build_vocab(samples)
batch = collate(samples, vocab, bucket_bounds={'min': 0., 'max': 100.})
model = StructuredKnowledgeHunter(
    len(vocab), d_model=32, n_layers=1, n_heads=2,
    n_fusion=2, dropout=0., planner_mode='unconstrained', max_steps=40,
).eval()
p = model.planner


def forbidden(*args, **kwargs):
    raise AssertionError('unconstrained inference must not group triples by entity')


with patch.object(p, '_emit_entity_triples', forbidden), \
        patch.object(p, '_entity_blocks', forbidden), \
        patch.object(p, '_apply_entity_constraint', forbidden):
    for beam in [1, 5]:
        ent, tri = model.decode(batch, beam_size=beam, max_entities=8, triples_per_entity=5)
        assert tri.shape[0] == len(samples)
        for b, row in enumerate(tri):
            selected = row[row >= 0]
            assert selected.numel() > 0
            assert selected.unique().numel() == selected.numel(), 'no repeated triples'
            assert not batch.triple_pad_mask[b, selected].any()
            hol = batch.hol_positions[b, ~batch.entity_pad_mask[b]]
            assert not torch.isin(selected, hol).any()
        # Entity output stays a diagnostic; it may be shorter than GT.
        assert ent.shape[0] == len(samples)
        print(f'PASS: beam={beam} decodes globally without entity grouping')


# Entity labels/owners must not influence the triple output.
for beam in [1, 5]:
    base = model.decode(batch, beam_size=beam, max_entities=8)[1]
    altered = deepcopy(batch)
    altered.gt_entities.fill_(-1)
    altered.gt_triple_owner.fill_(-1)
    altered.triple_entity_ids.fill_(0)
    again = model.decode(altered, beam_size=beam, max_entities=8)[1]
    assert torch.equal(base, again), 'triple decode depends on entity labels'
print('PASS: triple output independent of entity labels/owners/grouping ids')

# The entity budget only changes entity diagnostics, never triple candidates.
for beam in [1, 5]:
    _, t_all = model.decode(batch, beam_size=beam, max_entities=8)
    _, t_one = model.decode(batch, beam_size=beam, max_entities=1, triples_per_entity=1)
    assert torch.equal(t_all, t_one), 'entity cap / per-entity cap changed global triples'
print('PASS: max_entities / triples_per_entity do not gate the global triple pool')

# Triple count is not bounded by (selected entities x triples_per_entity):
# the grouped constrained path collapses to <=1 triple under this budget,
# the global pointer does not.
constrained = StructuredKnowledgeHunter(
    len(vocab), d_model=32, n_layers=1, n_heads=2,
    n_fusion=2, dropout=0., planner_mode='constrained', max_steps=40,
).eval()
constrained.load_state_dict(model.state_dict())
_, tri_c = constrained.decode(batch, beam_size=1, max_entities=1, triples_per_entity=1)
_, tri_u = model.decode(batch, beam_size=1, max_entities=1, triples_per_entity=1)
assert int((tri_c >= 0).sum(-1).max()) <= 1, 'grouped path should collapse under the cap'
assert int((tri_u >= 0).sum(-1).min()) > 1, 'global path must ignore the entity/top-k cap'
print('PASS: triple count exceeds selected_entities * triples_per_entity')
