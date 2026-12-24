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


def test_subject_split_and_overconfident_fit():
    from experiments.phase16.calibrate_4008 import fit, split

    rows = [{"domain": str(i % 6)} for i in range(24)]
    mask = split(rows)
    assert mask.sum() == 8
    assert np.array_equal(mask[:6], mask[6:12])
    p = np.tile([0.99, 0.01], (4, 1))
    y = np.array([0, 0, 0, 1])
    t = fit(p, y)
    assert t > 1
    assert abs(scale(p, t)[0, 0] - 0.75) < 0.001
