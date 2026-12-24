"""Recompute the development trajectory and audit the frozen archive offline."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("work/phase16")
ARCHIVE = ROOT / "archive"
HERE = Path(__file__).parent


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def verify():
    manifest = json.loads((HERE / "checkpoints.json").read_text())
    for r in manifest["files"]:
        p = ARCHIVE / "private" / r["path"]
        assert p.stat().st_size == r["bytes"] and checksum(p) == r["sha256"], p
    for name in ("dev.jsonl", "train.jsonl", "manifest.json"):
        if (ROOT / name).exists():
            assert checksum(ROOT / name) == checksum(ARCHIVE / "private" / name)
    if (ROOT / "source.jsonl").exists():
        assert json.loads((ARCHIVE / "private/manifest.json").read_text())[
            "source"
        ] == checksum(ROOT / "source.jsonl")
    return manifest


def numeric_audit():
    counts = [0, 0]
    with (ROOT / "source.jsonl").open() as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            if r["skill"] not in ("arithmetic_symbolic", "code_execution"):
                continue
            choices = r["questions"]["answer"]["criteria"].values()
            assert max(map(int, choices)) - 5 == int(r["expected"]["answer"])
            counts[0] += 1
            counts[1] += int(i < 5000)
    assert counts == [12000, 1250]
    return counts


def audit():
    manifest = verify()
    dev = read(ARCHIVE / "private/dev.jsonl")
    base = read(ROOT / "baseline.jsonl") if (ROOT / "baseline.jsonl").exists() else None
    assert len(dev) == 2688
    gold = np.array([r[1] for r in dev])
    results = {}
    labels = {}
    paths = [("v1", [p for _, _, p in base])] if base else []
    for name, steps in manifest["checkpoints"].items():
        for step in steps:
            key = f"{name}/{step}"
            paths.append((key, read(ARCHIVE / "private" / key / "scores.jsonl")))
    for key, rows in paths:
        assert len(rows) == 2688
        p = np.zeros((2688, 5))
        for i, (r, (_, y, n, _)) in enumerate(zip(rows, dev, strict=True)):
            assert (not base or y == base[i][1]) and len(r) == n and min(r) >= 0
            p[i, :n] = r
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
        labels[key] = p.argmax(1)
        h = labels[key] == gold
        if key == "v1":
            np.testing.assert_array_equal(h, [r[3] for r in dev])
        results[key] = {
            "correct": int(h.sum()),
            "confidence": p.max(1).mean(),
            "log_loss": -np.log(p[np.arange(len(rows)), gold]).mean(),
            "by_domain_correct": h.reshape(-1, 8).sum(0).tolist(),
        }
    disagreement = int((labels["runs/5000"] != labels["early/5000"]).sum())
    assert disagreement == 446
    return {
        "revision": manifest["revision"],
        "n": len(dev),
        "domains": [
            "route",
            "code",
            "preference",
            "quantity",
            "logic",
            "retrieval",
            "calendar",
            "tools",
        ],
        "shortcut_full_and_first_5000": numeric_audit()
        if (ROOT / "source.jsonl").exists()
        else None,
        "replay_disagreements": disagreement,
        "results": results,
    }


if __name__ == "__main__":
    result = audit()
    dest = HERE / "trajectory.json"
    expected = json.loads(dest.read_text())
    if result["shortcut_full_and_first_5000"] is None:
        print("Source JSONL absent. Generator shortcut audit skipped.")
    else:
        assert (
            result["shortcut_full_and_first_5000"]
            == expected["shortcut_full_and_first_5000"]
        )
    if "v1" not in result["results"]:
        print("Original baseline JSONL absent. V1 probability audit skipped.")
    assert len(result["results"].keys() - {"v1"}) == 20
    for name, row in result["results"].items():
        for field, value in row.items():
            np.testing.assert_allclose(
                value, expected["results"][name][field], rtol=1e-10
            )
    print(
        "Verified all pinned files, 20 development results and 5K disagreement count."
    )
