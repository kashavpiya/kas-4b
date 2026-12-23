import numpy as np
import pytest

from experiments.phase4.report import summarize


def test_perfect_confidence_in_last_bin():
    _,m = summarize(np.array([[[1.,0.],[0.,1.]]]),np.array([[0,1]]),np.array([[2.,4.]]))
    assert m["ece"]==m["brier"]==m["nll"]==0
    assert m["reliability"][0]["bin"]==9
    assert m["p50_ms"]==3


def test_confident_errors_count_in_calibration():
    _,m = summarize(np.array([[[.75,.25],[.75,.25]]]),np.array([[0,1]]),np.ones((1,2)))
    assert m["brier"]==.625 and m["ece"]==.25
    assert m["nll"]==pytest.approx(-np.log(.75*.25)/2)
