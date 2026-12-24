"""Read-only terminal dashboard for Kas v2. Run from the project root."""

import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from experiments.phase16.launch import REPO, ROOT


def accuracy(path):
    with path.open() as f:
        data = list(map(json.loads, f))
    if len(data) != 2688:
        raise ValueError("Incomplete development scores")
    return data


def snapshot(api):
    cfg = json.loads((ROOT / "budget.json").read_text())
    if cfg.get("curve_id") and cfg["curve_id"] != "pending":
        from experiments.phase16.curve_watch import curve_snapshot

        return curve_snapshot(api, cfg)
    job_id = cfg.get("continuation_id") or cfg.get("continuation") or cfg["run"]
    if not isinstance(job_id, str) or not re.fullmatch("[a-f0-9]{24}", job_id):
        job_id = cfg["run"]
    job = api.inspect_job(job_id=job_id, namespace="kpiya")
    balance = api.get_credits().balance_usd
    info = api.dataset_info(REPO, files_metadata=True)
    files = {s.rfilename for s in info.siblings if s.size}
    saved = sorted(
        int(p.split("/")[1])
        for p in files
        if re.fullmatch(r"runs/\d+/resume.pt", p)
        and p.replace("resume.pt", "adapter_model.safetensors") in files
    )
    logs = "\n".join(api.fetch_job_logs(job_id=job_id, namespace="kpiya", tail=60))
    steps = re.findall(r"trained (\d+) norm [^ ]+ examples/s ([\d.]+)", logs)
    count = max([int(x[0]) for x in steps] + saved + [0])
    rate = float(steps[-1][1]) if steps else 0
    bar = "=" * (count * 36 // 50000)
    lines = [
        f"KAS 4B   /   V2 TRAINING                    {datetime.now():%H:%M:%S %Z}",
        f"{job.status.stage}   NVIDIA L4   |   Credit ${balance:.2f}   |   Last reported step",
        f"[{bar:<36}]  {count:,} / 50,000  ({count / 500:.1f}%)",
        f"{rate:.2f} examples/s   |   Runtime {int(job.durations.running_secs or 0) // 60} min",
        "",
        "CHECKPOINT      DEV ACC.      vs V1      PRIVATE BACKUP",
    ]
    dev = accuracy(ROOT / "dev.jsonl")
    v1 = sum(r[3] for r in dev) / len(dev)
    lines.append(f"v1              {v1:6.2%}")
    for cursor in sorted(set(saved) | {1000, 5000, 12700, 25000, 35000, 50000}):
        name = f"runs/{cursor}/scores.jsonl"
        score = " " * 24
        if name in files:
            path = Path(
                hf_hub_download(REPO, name, repo_type="dataset", revision=info.sha)
            )
            preds = accuracy(path)
            acc = sum(
                p.index(max(p)) == r[1] for p, r in zip(preds, dev, strict=True)
            ) / len(dev)
            score = f"{acc:6.2%}       {(acc - v1) * 100:+6.2f} pp  "
        lines.append(
            f"{cursor:>6,}          {score} {'saved' if cursor in saved else 'pending'}"
        )
    lines.extend(
        ["", "Read only  |  Refresh 60s  |  Decisions via hourly automation", job.url]
    )
    return "\n".join(lines)


def main():
    api = HfApi(token=True)
    last = ""
    while True:
        try:
            last = snapshot(api)
            if "--once" in sys.argv:
                print(last)
                return
            with (ROOT / "watch.log").open("a") as out:
                print(datetime.now().isoformat(), last, file=out)
            print("\033[2J\033[H" + last, flush=True)
        except Exception as exc:
            if "--once" in sys.argv:
                raise
            print(
                f"Refresh failed ({type(exc).__name__}). Retrying in 60s.", flush=True
            )
        time.sleep(60)


if __name__ == "__main__":
    main()
