import numpy as np
import pytest

from experiments.phase15.report import metrics,interval


def test_frozen_reference_is_paired_before_bootstrap():
    ref = np.tile([0.,1.],64)
    paired = np.stack([ref,1-ref,ref])
    delta = paired-ref
    assert delta.mean()==0
    assert interval(np.zeros_like(delta),True)==[0.,0.]
    assert interval(np.tile([1.,-1.,0.],(160,1)).T)==[0.,0.]


def test_resample_mmlu_subjects_as_clusters():
    a = np.ones((3,128))
    a[:,:64]=-1
    low,high = interval(a,True)
    assert low<=-.375 and high>=.375


def test_native_metrics_are_one_run():
    y = np.array([0,1])
    p = np.array([[[.75,.25],[.75,.25]]])
    correct,m = metrics(p,y,np.array([[2.,4.]]))
    assert correct.tolist()==[[1.,0.]]
    assert m["accuracy"]["by_run"]==[.5]
    assert m["brier"]==.625 and m["mean_ms"]==3
    assert m["nll"]==pytest.approx(-np.log(.75*.25)/2)
