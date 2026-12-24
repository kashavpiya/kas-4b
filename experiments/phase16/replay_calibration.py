"""Fit the early replay adapters using the frozen 4,008 split and panel."""

import json

import numpy as np

from experiments.phase16.calibrate import OUT, REPO, ROOT, metrics, read, scale, score
from experiments.phase16.calibrate_4008 import DEST, fit
from experiments.phase16.headtohead import sha, source

REVISION = "acb7a64507ea1af6f4dda9a6344ab41960973e86"
HASHES = {
    "3512": "293115fa0824104e0eca241fbc726dbbe2a7fdf847cec4a7787082cfe458e966",
    "5000": "2a05a70fb09a70fb2b1a236f490ff1f6111863c117f649902bee4d0b09cac65f",
}
RESULT = ROOT / "replay-calibration"


def adapter_for(cursor):
    prefix = f"early/{cursor}/"
    config = json.loads(
        source(REPO, REVISION, prefix + "adapter_config.json").read_text()
    )
    assert config["r"] == 64 and config["lora_alpha"] == 128
    assert set(config["target_modules"]) == {"q_proj", "v_proj"}
    path = source(REPO, REVISION, prefix + "adapter_model.safetensors")
    assert sha(path) == HASHES[cursor]
    return path


def calibrate(cursor):
    folder = RESULT / cursor
    folder.mkdir(parents=True, exist_ok=True)
    rows = read(OUT / "fresh.jsonl") + read(OUT / "extra/fresh.jsonl")
    split = json.loads((DEST / "split.json").read_text())
    mask = np.array([r["id"] in split["fit"] for r in rows])
    assert len(rows) == 470 and mask.sum() == 400
    assert [r["id"] for r, m in zip(rows, mask, strict=True) if not m] == split[
        "validation"
    ]
    gold = np.array(["ABCD".index(r["expected"]["q"]) for r in rows])
    adapter = adapter_for(cursor)
    print("Verified", cursor, adapter.name, flush=True)
    p = score(cursor, rows, adapter=adapter, output=folder)
    assert p.shape == (470, 4) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
    t = fit(p[mask], gold[mask])
    q = scale(p[~mask], t)
    np.testing.assert_array_equal(q.argmax(1), p[~mask].argmax(1))
    result = {
        "adapter": f"early/{cursor}",
        "revision": REVISION,
        "sha256": HASHES[cursor],
        "temperature": t,
        "fit_n": 400,
        "raw": metrics(p[~mask], gold[~mask]),
        "scaled": metrics(q, gold[~mask]),
    }
    print(result, flush=True)
    (folder / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    (folder / "temperature.json").write_text(json.dumps({"temperature": t}) + "\n")


if __name__ == "__main__":
    import sys

    calibrate(sys.argv[1])
