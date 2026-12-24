import numpy as np

from experiments.phase16.calibrate import metrics, scale


def test_temperature_preserves_decisions():
    p = np.array([[0.05, 0.95], [0.55, 0.45]])
    q = scale(p, 5.6)
    np.testing.assert_allclose(q.sum(axis=1), 1)
    np.testing.assert_allclose(scale(p, 1), p)
    assert np.all(q.argmax(1) == p.argmax(1))
    assert np.all(q.max(1) < p.max(1))


def test_probability_scores():
    p = np.array([[0.75, 0.25], [0.25, 0.75]])
    m = metrics(p, np.array([0, 0]))
    assert m["correct"] == 1
    assert m["confidence"] == 0.75
    assert m["ece"] == 0.25
    assert m["brier"] == 0.625
    assert np.isclose(m["loss"], -np.log(0.75 * 0.25) / 2)
