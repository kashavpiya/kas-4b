import numpy as np

from experiments.phase16.headtohead_report import interval, probabilities


def test_temperature_from_logits():
    scores = [[10000, 9999, 9998, 9997], [-9000, -8999, -9001, -9002]]
    p = probabilities(scores, 1)
    q = probabilities(scores, 3.496)
    np.testing.assert_allclose(q.sum(axis=1), 1)
    assert np.all(p.max(axis=1) > q.max(axis=1))
    assert np.array_equal(p.argmax(1), q.argmax(1))


def test_stratified_intervals_preserve_weights():
    domain = np.array(["openbook", "easy", "hellaswag", "hellaswag", "challenge"])
    delta = np.array([[0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.0, 1.0]])
    np.testing.assert_allclose(interval(delta, domain), [[0.4, 0.4], [1, 1]])
