from itertools import combinations

import numpy as np
import pytest

from experiments.phase5.prepare import margin
from experiments.phase5.report import bootstrap, compare


def test_random_replay_matches_all_equal_size_subsets():
    a = np.array([[0.,0,1,1]])
    b = np.array([[1.,1,0,1]])
    times = np.array([[2.,4,6,8]])
    r = compare(a,b,np.ones_like(a),times,a==0)
    p = r["policies"]
    assert p["selective"]["accuracy"]==1
    assert p["selective"]["mean_ms"]==2.5
    assert p["direct_repeat"]["mean_ms"]==5
    subsets = [np.isin(np.arange(4),s) for s in combinations(range(4),2)]
    assert p["random"]["accuracy"]==pytest.approx(np.mean([np.where(s,b,a) for s in subsets]))
    assert p["random"]["mean_ms"]==np.mean([1+s*times for s in subsets])


def test_random_budget_per_seed_and_zero_effect():
    a = np.zeros((3,120))
    b = np.ones_like(a)
    route = a.astype(bool)
    route[0] = True
    r = compare(a,b,b,b,route)
    assert r["policies"]["random"]["accuracy_by_seed"]==[1,0,0]
    assert bootstrap(b,route)==[0.,0.]
    assert margin([.3,.1,.3,.3])==0
