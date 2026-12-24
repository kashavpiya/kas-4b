"""One-time launch after reviewing probe throughput and the user's $6 floor."""

import fcntl
import json
from pathlib import Path

from huggingface_hub import HfApi, get_token

from experiments.phase16.budget import check_queue
from experiments.phase16.build import ROOT

REPO = "kpiya/kas-v2-phase16-private"


def launch():
    api = HfApi(token=True)
    path = ROOT / "budget.json"
    with (ROOT / "probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = json.loads(path.read_text())
        assert cfg["committed_cents"] == 22 and "run" not in cfg
        assert api.whoami()["name"] == "kpiya" and api.dataset_info(REPO).private
        assert api.inspect_job(job_id=cfg["probe"]).status.stage == "COMPLETED"
        assert "PASS 16 seconds" in (ROOT / "probe.log").read_text()
        check_queue(api)
        hw = next(h for h in api.list_jobs_hardware() if h.name == "l4x1")
        assert (hw.availability, hw.unit_cost_micro_usd, hw.unit_label) == (
            "available",
            13333,
            "minute",
        )
        credits = api.get_credits()
        assert (
            credits.billing_mode == "prepaid"
            and abs(credits.balance_usd - 13.72251) < 0.00001
        )
        minutes = 565
        cents = ((minutes + 1) * 80 + 59) // 60
        assert (
            cents + 4 <= cfg["limit_cents"] - cfg["reserve_cents"]
            and credits.balance_usd - cents / 100 >= 6
        )
        rev = (ROOT / "revision").read_text()
        assert api.dataset_info(REPO).sha == rev
        script = Path(__file__).with_name("train.py").read_text()
        compile(script, "train.py", "exec")
        cfg.update(
            probe_cents=4,
            committed_cents=cents + 4,
            run="pending",
            minutes=minutes,
            run_before=credits.balance_usd,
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
            env={
                "SCRIPT": script,
                "REPO": REPO,
                "REV": rev,
                "STOP_SECONDS": str((minutes - 15) * 60),
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            },
            secrets={"HF_TOKEN": get_token()},
            flavor="l4x1",
            timeout=minutes * 60,
            attempts=1,
        )
        cfg["run"] = job.id
        save()
        print(job.url)


if __name__ == "__main__":
    launch()
