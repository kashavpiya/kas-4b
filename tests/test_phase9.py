import numpy as np
import pytest

from experiments.phase9.design import generate
from experiments.phase9.check import validate
from experiments.phase9.report import matrix, interval, metrics


def test_generated_keys_and_balance():
    rows = generate()
    validate(rows)
    rows[0]["expected"]["q"]="?"
    with pytest.raises(AssertionError):
        validate(rows)


def test_order_independent_pairs():
    rows = generate()[::-1]
    scores = []
    for row in rows:
        y = "ABCD".index(row["expected"]["q"])
        pred = (y+int(row["id"][-1]))%4
        scores.append(dict(id=row["id"],gold=y,pred=pred,probs=np.eye(4)[pred].tolist()))
    values = metrics(np.stack([matrix(rows,scores)]*3))
    assert values["first"].mean()==1
    assert values["both"].mean()==values["second"].mean()==0


def test_resample_families_and_preserve_seed_pairing():
    d = np.zeros((3,8,24))
    d[0]=1
    d[1]=-1
    assert interval(d)==[0.,0.]
    d[:,:4]=1
    low,high = interval(d)
    assert low<.3 and high>.7
