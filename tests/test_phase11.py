import numpy as np
import pytest

from experiments.phase11.design import generate,validate,KEYS,digest
from experiments.phase11.report import reconstruct,metrics,estimate


def test_perfect_selection_and_balanced_fixed_letter():
    rows = generate()
    validate(rows)
    for fixed in (False,True):
        preds = []
        for row in rows:
            y = KEYS.index(row["expected"]["q"])
            p = 0 if fixed else y
            preds.append(dict(id=digest(row["questions"]),gold=y,pred=p,probs=np.eye(4)[p].tolist()))
        m = metrics(*reconstruct(rows,preds))
        assert m["accuracy"].mean()==(.25 if fixed else 1)
        assert m["stable"].mean()==m["all_correct"].mean()==int(not fixed)
        assert m["disagreement"].mean()==int(fixed)


def test_stable_wrong_is_separate():
    m = metrics(np.ones((2,4)),np.zeros((2,4)))
    assert m["stable_wrong"].mean()==1 and not m["all_correct"].any()


def test_incorrect_annotation_rejected():
    rows = generate()
    r = next(r for r in rows if r["view"]=="annotated")
    r["questions"]["q"]["criteria"]["A"]="(1 + 2) = 4 cm"
    with pytest.raises(AssertionError):
        validate(rows)


def test_stratified_interval():
    x = np.zeros((3,4,12))
    x[:,0] = 1
    assert estimate(x)["ci95"]==[.25,.25]


def test_semantic_ensemble_and_ties():
    from experiments.phase11.ensemble import combine
    rows = [r for r in generate() if r["block"]==0 and r["view"]=="expression"]
    fixed = {digest(r["questions"]):[1,0,0,0] for r in rows}
    assert combine(rows,fixed)==(.25,True)
    perfect = {digest(r["questions"]):np.eye(4)[KEYS.index(r["expected"]["q"])].tolist() for r in rows}
    assert combine(rows,perfect)==(1.,False)
