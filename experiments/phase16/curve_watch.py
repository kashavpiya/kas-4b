"""Display the finer-grained replay and retain a local CSV of measured points."""

import csv
import json
from datetime import datetime

from experiments.phase16.calibrate import metrics, np, scale
from experiments.phase16.watch import REPO, ROOT, Path, accuracy, hf_hub_download


def curve_snapshot(api, cfg):
    early = cfg.get("early_id")
    if early == "pending":
        return "10K saved. Reserving 1K-5K replay."
    job = api.inspect_job(job_id=early or cfg["curve_id"])
    label = "1K-5K REPLAY" if early else "5K-10K REPLAY"
    info = api.dataset_info(REPO, files_metadata=True)
    saved = {s.rfilename for s in info.siblings if s.size}
    out = ROOT / "curve"
    dev = accuracy(ROOT / "dev.jsonl")
    g = np.array([r[1] for r in dev])
    temps = json.loads((out / "temperatures.json").read_text())
    lines = [
        f"KAS V2   {label}   {datetime.now():%H:%M:%S}   {job.status.stage}   ${api.get_credits().balance_usd:.2f}",
        "Examples   Accuracy   Confidence   Log loss    Scaled loss (fixed T)",
    ]
    rows = []
    paths = sorted(
        {
            p.rsplit("/", 1)[0]
            for p in saved
            if p.startswith(("curve/", "early/")) and p.endswith("/scores.jsonl")
        }
        | {"runs/1000", "runs/5000"},
        key=lambda p: (int(p.split("/")[1]), p),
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
            local = out / (prefix.replace("/", "-") + ".jsonl")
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
        tag = prefix.split("/")[-1] + ("*" if prefix == "early/5000" else "")
        lines.append(
            f"{tag:>7}    {m['correct'] / len(g):7.2%}      {m['confidence']:7.2%}       {m['loss']:.3f}       {scaled['loss']:.3f}"
        )
    with (out / "curve.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines.append("Refresh 60s  |  * replayed 5K  |  1K-5K sweep  |  2h cap")
    lines.append(job.url)
    return "\n".join(lines)
