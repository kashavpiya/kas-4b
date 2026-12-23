import numpy as np
import pytest

from experiments.gate4.design import digest
from experiments.phase10.design import generate,KEYS
from experiments.phase10.check import validate,length
from experiments.phase10.report import estimate,reconstruct


def test_equivalent_units_and_exact_division():
    assert length("(105 / 7) cm")==length("150 mm")
    assert length("(14 - 2) cm")==length("(4 * 3) cm")


def test_bad_key_rejected():
    rows = generate()
    validate(rows)
    rows[0]["expected"]["q"]="?"
    with pytest.raises(AssertionError):
        validate(rows)


def test_shared_prompts_and_rotation():
    rows = generate()
    perfect = {}
    for r in rows:
        k = digest(r["questions"])
        y = KEYS.index(r["expected"]["q"])
        perfect[k] = dict(id=k,gold=y,pred=y,probs=np.eye(4)[y].tolist())
    result = reconstruct(rows,list(perfect.values()))
    assert result["rotate_changed_choice"].mean()==0
    assert result["both_directions_correct"].mean()==1
    assert result["smallest_changed_choice"].mean()==1


def test_block_resampling():
    a = np.ones((3,4,24))
    a[:,:2] = -1
    assert estimate(a)["ci95"]==[0.,0.]
