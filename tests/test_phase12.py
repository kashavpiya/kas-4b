import numpy as np
import pytest

from experiments.phase12.design import generate, validate, KEYS
from experiments.phase12.report import combine,replay


def test_crossed_literal_labels():
    rows = generate()
    validate(rows)
    rows[0]["gold"] = (rows[0]["gold"]+1)%4
    with pytest.raises(AssertionError):
        validate(rows)


def test_distinguish_letter_and_slot():
    rows = generate()
    for letter in (True,False):
        preds = []
        for row in rows:
            index = 0 if letter else KEYS.index(next(iter(row["options"])))
            preds.append(dict(id=row["id"],probs=np.eye(4)[index].tolist(),ms=1))
        g,a,t = replay(rows,preds)
        grid = g.mean(axis=(0,1))
        assert np.all((grid[:,0] if letter else grid[0,:])==1)
        assert np.all((grid[:,1:] if letter else grid[1:,:])==0)
        assert all(np.all(v==.25) for v in a.values())
        assert all(t[k].mean()==n for k,n in zip(("one","two","four"),(1,2,4)))


def test_opposite_pair_and_tie_credit():
    views = {i:({10:float(i<2),20:float(i>=2)},i+1) for i in range(4)}
    acc,times = combine(views)
    assert times["two"]==[4,6,4,6]
    assert times["four"]==[10]*4
    assert all(v==.5 for v in acc.values())
