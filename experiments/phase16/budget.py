"""Read-only preflight. Never submit jobs or change account settings."""
import json
from pathlib import Path

CHECKS = (1000, 5000, 12700, 25000, 35000, 50000)


def allowance(config, hourly_cents, *, pilot):
    """Round charges up to whole cents and allow one extra billed minute."""
    cap, reserve, used, test = (config[k] for k in (
        "limit_cents", "reserve_cents", "committed_cents", "pilot_minutes"))
    if any(type(x) is not int or x < 0 for x in (cap, reserve, used, test, hourly_cents)):
        raise ValueError("Expected nonnegative whole units")
    if not hourly_cents or config["flavor"] != "l4x1":
        raise ValueError("Verify L4 rate and hardware")
    available = cap - reserve - used
    minutes = test if pilot else available * 60 // hourly_cents - 1
    cost = ((minutes + 1) * hourly_cents + 59) // 60
    if minutes <= 0 or cost > available:
        raise ValueError("Insufficient budget")
    return minutes, cost


def check_queue(api):
    account = api.whoami()["name"]
    jobs = list(api.list_jobs(namespace=account))
    for job in jobs:
        if job.status.stage not in {"COMPLETED", "CANCELED", "FAILED", "ERROR", "DELETED"}:
            raise RuntimeError("Active or unknown job status. Review before proceeding.")
    return len(jobs)


if __name__ == "__main__":
    from huggingface_hub import HfApi

    config = json.loads(Path("work/phase16/budget.json").read_text())
    print("Pilot minutes and maximum cents at 80 cents/hour", allowance(config, 80, pilot=True))
    print("Remote jobs reviewed", check_queue(HfApi(token=True)))
