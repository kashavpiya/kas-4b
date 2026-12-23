import pytest

from experiments.phase6.audit import inspect, summarize


def event(a,b):
    def arm(p):
        return dict(probs=p,pred=p.index(max(p)))
    return inspect(dict(once_lastmap=arm(a),exact_lastmap=arm(b)),0,3,.2)


def test_damage_to_runner_up_and_confidence_increase():
    c = event([.5,.4,.1],[.1,.8,.1])
    assert c["damage"]==c["damage_routed"]==c["damage_runner_up"]==c["damage_confidence_up"]==1
    assert c["repair"]==0


def test_wrong_switches_are_not_repairs():
    e = event([.1,.6,.3],[.2,.1,.7])
    c = summarize([e]*3)
    assert c["wrong_to_other_wrong"]==3 and c["never_correct"]==1
    assert c["repair"]==c["damage"]==0


def test_seed_majority_is_one_question():
    fix = event([.2,.7,.1],[.7,.2,.1])
    unchanged = event([.9,.1,0],[.9,.1,0])
    c = summarize([fix,fix,unchanged])
    assert c["repair"]==2 and c["repair_majority"]==1 and c["repair_unanimous"]==0
    assert not c["never_correct"]


def test_invalid_probabilities_rejected():
    with pytest.raises(AssertionError):
        event([1.,.1,.1],[.1,.8,.1])
