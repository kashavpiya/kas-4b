"""One-time launch after reviewing probe throughput and the user's $6 floor."""

import fcntl
import json
from pathlib import Path

from huggingface_hub import HfApi, get_token

from experiments.phase16.budget import check_queue
from experiments.phase16.build import ROOT

REPO = "kpiya/kas-v2-phase16-private"


def launch(curve=False, early=False):
    assert not early or curve
    api = HfApi(token=True)
    path = ROOT / "budget.json"
    with (ROOT / "probe.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = json.loads(path.read_text())
        if early:
            assert "early_id" not in cfg
            assert cfg["curve_id"] == "6b2cb2deb24e6835cb63160b"
            assert api.inspect_job(job_id=cfg["curve_id"]).status.stage == "CANCELED"
            assert cfg.get("verified_10008") or (
                cfg.get("manual_switch_at") == 9000 and cfg.get("verified_9000")
            )
        elif curve:
            assert cfg["committed_cents"] == 759 and "curve_id" not in cfg
            assert api.inspect_job(job_id=cfg["run"]).status.stage == "CANCELED"
        else:
            assert cfg["committed_cents"] == 22 and "run" not in cfg
        assert api.whoami()["name"] == "kpiya" and api.dataset_info(REPO).private
        assert api.inspect_job(job_id=cfg["probe"]).status.stage == "COMPLETED"
        assert "PASS 16 seconds" in (ROOT / "probe.log").read_text()
        check_queue(api)
        hw = next(h for h in api.list_jobs_hardware() if h.name == "l4x1")
        assert hw.availability in {"available", "low"}
        assert (hw.unit_cost_micro_usd, hw.unit_label) == (13333, "minute")
        credits = api.get_credits()
        assert credits.billing_mode == "prepaid" and (
            curve or abs(credits.balance_usd - 13.72251) < 0.00001
        )
        minutes = 120 if early else (180 if curve else 565)
        cents = ((minutes + 1) * 80 + 59) // 60
        assert (
            cents + cfg["committed_cents"] <= cfg["limit_cents"] - cfg["reserve_cents"]
            and credits.balance_usd - cents / 100 >= 6
        )
        rev = (ROOT / "revision").read_text()
        extra = {}
        if curve:
            checkpoint = "7fba240b191652df9a804beb5e320e7d9735cc0f"
            assert rev == "e3a27e948db7f23366678a123a31f6e7fcb62d55"
            files = api.list_repo_files(REPO, repo_type="dataset", revision=checkpoint)
            start = "1000" if early else "5000"
            assert f"runs/{start}/resume.pt" in files
            prefix = "early/" if early else "curve/"
            assert not any(
                f.startswith(prefix)
                for f in api.list_repo_files(REPO, repo_type="dataset")
            )
            extra = {"RESUME": start, "RESUME_REV": checkpoint, "CURVE": "1"}
        else:
            assert api.dataset_info(REPO).sha == rev
        script = Path(__file__).with_name("train.py").read_text()
        compile(script, "train.py", "exec")
        key = "early_id" if early else ("curve_id" if curve else "run")
        if curve:
            used = round((cfg["before_usd"] - credits.balance_usd) * 100)
            assert 0 <= used <= cfg["committed_cents"]
            phase = "early" if early else "curve"
            cfg[phase + "_before"] = credits.balance_usd
            cfg[phase + "_minutes"] = minutes
            cfg["previous_cents"] = used
            cfg["committed_cents"] = used + cents
        else:
            cfg.update(
                probe_cents=4,
                committed_cents=cents + 4,
                minutes=minutes,
                run_before=credits.balance_usd,
            )
        cfg[key] = "pending"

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
                **extra,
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
        cfg[key] = job.id
        save()
        print(job.url)


if __name__ == "__main__":
    launch()
