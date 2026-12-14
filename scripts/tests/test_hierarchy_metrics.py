"""Hierarchy agreement must stay bounded, including triple-only predictions."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from skh.metrics.content_selection import entity_hierarchy_accuracy

def metric(pt, pe, ge, owners):
    return entity_hierarchy_accuracy([set(pt)], [set(pe)], [set()], [set(ge)], [owners])

# Three predicted entities, one gold entity: the old recall was 3.0.
r = metric([0,1,2], [0,1,2], [0], [0,1,2])
assert (r.precision, r.recall, r.f1) == (1.,1.,1.)
# An entity prediction with no associated triple lowers coverage recall.
r = metric([0], [0,1], [0,1,2], [0,1])
assert r.precision == 1. and r.recall == .5
# An unmapped entity lowers precision; padding and invalid indices are excluded.
r = metric([-1,0,1,99], [0,1], [], [0,2,-1])
assert r.precision == .5 and r.recall == .5
assert metric([], [], [], []).f1 == 0.
print('PASS: hierarchy agreement is bounded; coverage, extra entities and invalid indices handled')
