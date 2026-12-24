"""One-shot local guard for the 10K to 1K handoff."""

import fcntl
import json
import time
from datetime import datetime

from huggingface_hub import HfApi

from experiments.phase16.launch import REPO, ROOT, launch

JOB = "6b2cb2deb24e6835cb63160b"
BUDGET = ROOT / "budget.json"


def complete(info):
    files = {s.rfilename: s.size for s in info.siblings}
    return all(
        files.get("curve/10008/" + name, 0) >= size
        for name, size in [
            ("adapter_model.safetensors", 94000000),
            ("resume.pt", 280000000),
            ("scores.jsonl", 2688),
            ("adapter_config.json", 1),
        ]
    )


def check(api):
    cfg = json.loads(BUDGET.read_text())
    if "early_id" in cfg:
        print("Existing reservation", cfg["early_id"])
        return True
    assert cfg["curve_id"] == JOB and api.whoami()["name"] == "kpiya"
    info = api.dataset_info(REPO, files_metadata=True)
    assert info.private
    stage = api.inspect_job(job_id=JOB).status.stage
    print(datetime.now().isoformat(), stage, "10K saved", complete(info), flush=True)
    if not complete(info):
        if stage != "RUNNING":
            raise RuntimeError("Replay stopped before 10K")
        return False
    if stage == "RUNNING":
        api.cancel_job(job_id=JOB)
        return False
    if stage != "CANCELED":
        raise RuntimeError("Wait for cancellation")
    with (ROOT / "probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg = json.loads(BUDGET.read_text())
        if "early_id" in cfg:
            return True
        cfg["verified_10008"] = info.sha
        tmp = BUDGET.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg) + "\n")
        tmp.replace(BUDGET)
    launch(curve=True, early=True)
    return True


if __name__ == "__main__":
    api = HfApi(token=True)
    with (ROOT / "handoff.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in range(1080):
            try:
                if check(api):
                    break
            except Exception as e:
                print("Guard error", type(e).__name__, flush=True)
                if "early_id" in json.loads(BUDGET.read_text()):
                    raise
            time.sleep(10)
