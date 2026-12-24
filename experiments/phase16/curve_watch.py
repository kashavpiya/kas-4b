"""Display the finer-grained replay and retain a local CSV of measured points."""

import csv
import json
from datetime import datetime

from experiments.phase16.calibrate import metrics, np, scale
from experiments.phase16.watch import REPO, ROOT, Path, accuracy, hf_hub_download


def curve_snapshot(api, cfg):
    job = api.inspect_job(job_id=cfg["curve_id"])
    info = api.dataset_info(REPO, files_metadata=True)
    saved = {s.rfilename for s in info.siblings if s.size}
    out = ROOT / "curve"
    dev = accuracy(ROOT / "dev.jsonl")
    g = np.array([r[1] for r in dev])
    temps = json.loads((out / "temperatures.json").read_text())
    lines = [
        f"KAS V2   5K-15K REPLAY   {datetime.now():%H:%M:%S}   {job.status.stage}   ${api.get_credits().balance_usd:.2f}",
        "Examples   Accuracy   Confidence   Log loss    Scaled loss (fixed T)",
    ]
    rows = []
    paths = ["runs/5000"] + sorted(
        {
            p.rsplit("/", 1)[0]
            for p in saved
            if p.startswith("curve/") and p.endswith("/scores.jsonl")
        },
        key=lambda p: int(p.split("/")[1]),
    )
    for prefix in ["v1", *paths]:
        if prefix == "v1":
            pred = [r[2] for r in accuracy(ROOT / "baseline.jsonl")]
            t = temps["v1"]
        else:
            if not all(
                prefix + "/" + file in saved
                for file in ("adapter_model.safetensors", "resume.pt", "scores.jsonl")
            ):
                continue
            local = out / (prefix.split("/")[1] + ".jsonl")
            if not local.exists():
                src = Path(
                    hf_hub_download(
                        REPO,
                        prefix + "/scores.jsonl",
                        repo_type="dataset",
                        revision=info.sha,
                    )
                )
                local.write_bytes(src.read_bytes())
            pred = accuracy(local)
            t = temps["5k"]
        p = np.zeros((len(g), 5))
        for i, (v, r) in enumerate(zip(pred, dev, strict=True)):
            assert len(v) == r[2]
            p[i, : len(v)] = v
        m = metrics(p, g)
        adjusted = scale(p, t)
        adjusted[p == 0] = 0
        adjusted /= adjusted.sum(1, keepdims=True)
        scaled = metrics(adjusted, g)
        rows.append(
            {
                "checkpoint": prefix,
                **m,
                "temperature": t,
                "scaled_loss": scaled["loss"],
                "scaled_brier": scaled["brier"],
            }
        )
        lines.append(
            f"{prefix.split('/')[-1]:>7}    {m['correct'] / len(g):7.2%}      {m['confidence']:7.2%}       {m['loss']:.3f}       {scaled['loss']:.3f}"
        )
    with (out / "curve.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines.append("Private checkpoints only  |  Refresh 60s  |  3h hard limit")
    lines.append(job.url)
    return "\n".join(lines)
