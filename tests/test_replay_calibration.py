from types import SimpleNamespace

import numpy as np

from experiments.phase16 import replay_calibration
from experiments.phase16.calibrate import metrics
from experiments.phase16.replay_report import outcomes


def test_checkpoint_is_replay(monkeypatch):
    calls = []

    def fake_source(repo, rev, filename):
        calls.append(filename)
        return SimpleNamespace(
            read_text=lambda: (
                '{"r":64,"lora_alpha":128,"target_modules":["v_proj","q_proj"]}'
            )
        )

    monkeypatch.setattr(replay_calibration, "source", fake_source)
    monkeypatch.setattr(
        replay_calibration, "sha", lambda path: replay_calibration.HASHES["5000"]
    )
    replay_calibration.adapter_for("5000")
    assert calls == [
        "early/5000/adapter_config.json",
        "early/5000/adapter_model.safetensors",
    ]


def test_paired_inputs_agree_with_metrics():
    p = np.array([[0.2, 0.4, 0.1, 0.3], [0.1, 0.1, 0.2, 0.6]])
    g = np.array([1, 0])
    m = metrics(p, g)
    np.testing.assert_allclose(outcomes(p, g).mean(0), [50, m["loss"], m["brier"]])
