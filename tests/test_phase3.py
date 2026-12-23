import numpy as np

from experiments.phase3.prepare import grams
from experiments.phase3.report import ARMS, interval, metrics


def test_screen_ignores_case_and_punctuation():
    assert grams("One, TWO three four five six?") == {"one two three four five six"}


def test_agreement_can_be_wrong():
    row = dict(gold=0,old=1)
    for k in ARMS:
        row[k] = dict(pred=1,probs=[0.25,0.75],ms=1)
    result = metrics([row])
    assert result["agreement"][0] == result["stale"][0] == 1
    assert result["both_correct"][0] == 0
    assert result["exact_brier"][0] == 1.125


def test_cluster_resampling_keeps_paired_effects():
    assert interval(np.full((8,16),0.5)) == [0.5,0.5]
    # With two internally homogeneous subjects, both extremes must be sampled.
    assert interval(np.array([[-1,-1],[1,1]])) == [-1,1]
