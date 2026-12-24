"""Prepare a bounded compatibility job. Dispatch only after account settings review."""

import base64
import hashlib
import json
import zlib
from pathlib import Path

from experiments.phase16.budget import allowance, check_queue
from experiments.phase16.build import ROOT


def sample():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    path = ROOT / "train.jsonl"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["train"]:
        raise ValueError("Unexpected dataset digest")
    with path.open() as f:
        batch = [json.loads(next(f)) for _ in range(48)]
        longest = max(map(json.loads, f), key=lambda row: len(row[0]))
    assert len(longest[0]) == manifest["longest"]
    batch[0] = longest
    return base64.b64encode(
        zlib.compress(json.dumps([manifest["codes"], batch]).encode())
    ).decode()


def dispatch():
    import fcntl

    from huggingface_hub import HfApi

    api = HfApi(token=True)
    payload = sample()
    script = Path(__file__).with_name("smoke.py").read_text()
    path = ROOT / "budget.json"
    with (ROOT / "probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = json.loads(path.read_text())
        if cfg["committed_cents"] or cfg.get("probe"):
            raise RuntimeError("Review previous spending first")
        if api.whoami()["name"] != "kpiya":
            raise RuntimeError("Wrong account")
        check_queue(api)
        hardware = next(h for h in api.list_jobs_hardware() if h.name == "l4x1")
        if (
            hardware.availability,
            hardware.unit_label,
            hardware.unit_cost_micro_usd,
        ) != ("available", "minute", 13333):
            raise RuntimeError("Review hardware and rate")
        cfg["pilot_minutes"] = 15
        minutes, cost = allowance(cfg, 80, pilot=True)
        billing = api.get_credits()
        if billing.billing_mode != "prepaid" or billing.balance_usd < 6 + cost / 100:
            raise RuntimeError("Insufficient credit margin")
        cfg.update(
            committed_cents=cost, probe="pending", before_usd=billing.balance_usd
        )

        def save():
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cfg) + "\n")
            tmp.replace(path)

        save()
        job = api.run_job(
            image="pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime",
            command=[
                "bash",
                "-ec",
                'pip install -q transformers==4.55.4 peft==0.17.1 accelerate==1.10.1 && python -u -c "$SCRIPT"',
            ],
            env={"SCRIPT": script, "SAMPLE": payload},
            flavor="l4x1",
            timeout=minutes * 60,
            attempts=1,
        )
        cfg["probe"] = job.id
        save()
        print(job.id)


if __name__ == "__main__":
    print("Dry run, encoded sample bytes", len(sample()))
