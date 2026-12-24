"""Local MLX calibration on subject-disjoint public MMLU validation subsets."""

import hashlib
import json
import random

import numpy as np
from huggingface_hub import hf_hub_download

from experiments.phase16.calibrate import OUT, REPO, ROOT, metrics, read, scale, score

REV = "5a5896525b007e81349ae91d40634c89e1efbaed"
DEST = ROOT / "calibration-4008"


def split(rows):
    subjects = sorted({r["domain"] for r in rows})
    random.Random(4008).shuffle(subjects)
    held = set(subjects[: len(subjects) // 3])
    return np.array([r["domain"] in held for r in rows])


def fit(p, g):
    def loss(t):
        return -np.log(scale(p, t)[np.arange(len(g)), g]).mean()

    return float(min(np.geomspace(0.5, 30, 1001), key=loss))


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    rows = read(OUT / "fresh.jsonl") + read(OUT / "extra/fresh.jsonl")
    assert len(rows) == len({r["id"] for r in rows}) == 470
    test = split(rows)
    assert 0 < test.sum() < len(rows)
    spec = {
        k: [r["id"] for r, m in zip(rows, test, strict=True) if m == flag]
        for k, flag in [("fit", False), ("validation", True)]
    }
    (DEST / "split.json").write_text(json.dumps(spec, indent=2))
    print("Fit", sum(~test), "validation", sum(test))

    def fetch(filename):
        return hf_hub_download(
            REPO, "early/4008/" + filename, revision=REV, repo_type="dataset"
        )

    with open(fetch("adapter_config.json")) as f:
        config = json.load(f)
    assert (
        config["r"] == 64
        and config["lora_alpha"] == 128
        and set(config["target_modules"]) == {"q_proj", "v_proj"}
    )
    path = fetch("adapter_model.safetensors")
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    print("Verified adapter configuration", sha)
    g = np.array(["ABCD".index(r["expected"]["q"]) for r in rows])
    p = score("4008", rows, adapter=path, output=DEST)
    assert p.shape == (470, 4) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    t = fit(p[~test], g[~test])
    q = scale(p[test], t)
    assert np.array_equal(q.argmax(1), p[test].argmax(1))
    report = {
        "adapter_sha256": sha,
        "revision": REV,
        "checkpoint": 4008,
        "temperature": t,
        "fit_n": int(sum(~test)),
        "raw": metrics(p[test], g[test]),
        "scaled": metrics(q, g[test]),
    }
    print(json.dumps(report, indent=2))
    (DEST / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (DEST / "temperature.json").write_text(json.dumps({"temperature": t}) + "\n")


if __name__ == "__main__":
    main()
