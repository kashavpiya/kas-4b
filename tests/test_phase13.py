import numpy as np
import pytest
from experiments.phase13.design import generate,KEYS
from experiments.phase13.check import validate
from experiments.phase13.report import metrics,reconstruct,estimate


def test_layout_equivalence_and_key_integrity():
    rows = generate()
    validate(rows)
    rows[0]["gold"] = (rows[0]["gold"]+1)%4
    with pytest.raises(AssertionError):
        validate(rows)


def test_position_and_diagonal_scoring():
    rows = generate()
    preds = []
    for r in rows:
        pick = KEYS.index(next(iter(r["options"])))
        if r["offset"]==0:
            pick = r["gold"]
        preds.append(dict(id=r["id"],probs=np.eye(4)[pick].tolist(),ms=1,tokens=80))
    acc,_,_ = reconstruct(rows,preds)
    m = metrics(acc)
    assert np.all(m["conventional"]==1)
    assert np.all(m["first"]==1)
    assert np.all(m["later"]==.25)
    assert np.all(m["overall"]==7/16)


def test_family_resampling_keeps_seed_pairs():
    x = np.zeros((3,8,6))
    x[0]=1
    x[1]=-1
    x[:,0]=1
    assert estimate(x)["ci95"]==[.125,.125]
