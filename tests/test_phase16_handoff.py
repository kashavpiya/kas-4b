import json
from types import SimpleNamespace
from unittest.mock import Mock

from experiments.phase16 import handoff


def test_guard_requires_complete_upload_and_confirmed_stop(monkeypatch, tmp_path):
    api = Mock()
    api.whoami.return_value = {"name": "kpiya"}
    info = SimpleNamespace(private=True, sha="verified", siblings=[])
    api.dataset_info.return_value = info
    api.inspect_job.return_value.status.stage = "RUNNING"
    monkeypatch.setattr(handoff, "ROOT", tmp_path)
    monkeypatch.setattr(handoff, "BUDGET", tmp_path / "budget.json")
    handoff.BUDGET.write_text(json.dumps({"curve_id": handoff.JOB}))
    launch = Mock()
    monkeypatch.setattr(handoff, "launch", launch)
    for f in [
        "adapter_model.safetensors",
        "resume.pt",
        "scores.jsonl",
        "adapter_config.json",
    ]:
        assert not handoff.check(api)
        api.cancel_job.assert_not_called()
        info.siblings.append(
            SimpleNamespace(rfilename="curve/10008/" + f, size=300000000)
        )
    assert not handoff.check(api)
    api.cancel_job.assert_called_once_with(job_id=handoff.JOB)
    launch.assert_not_called()
    api.inspect_job.return_value.status.stage = "CANCELED"
    assert handoff.check(api)
    launch.assert_called_once_with(curve=True, early=True)
    handoff.BUDGET.write_text(json.dumps({"early_id": "pending"}))
    assert handoff.check(api)
    assert launch.call_count == 1
