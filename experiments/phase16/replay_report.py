"""Check calibration transfer with paired comparisons on the frozen panel."""

import json

import numpy as np

from experiments.phase16.calibrate import metrics, read
from experiments.phase16.headtohead import DIR, SOURCES, sha
from experiments.phase16.headtohead_report import interval, probabilities
from experiments.phase16.replay_calibration import HASHES, RESULT, REVISION


def paired(delta, domain):
    bounds = interval(delta, domain)
    return {
        key: {"mean": v, "ci95": b.tolist()}
        for key, v, b in zip(
            ["accuracy_pp", "log_loss", "brier"],
            delta.mean(axis=0),
            bounds,
            strict=True,
        )
    }


def outcomes(p, gold):
    y = p[np.arange(len(p)), gold]
    return np.column_stack(
        [100 * (p.argmax(1) == gold), -np.log(y), (p * p).sum(1) - 2 * y + 1]
    )


def report():
    spec = json.loads((DIR / "manifest.json").read_text())
    assert spec["sha256"] == sha(DIR / "items.jsonl")
    items = read(DIR / "items.jsonl")
    assert len(items) == 1000
    gold = np.array(["ABCD".index(r["expected"]["q"]) for r in items])
    domains = np.array([r["domain"] for r in items])
    ids = [r["id"] for r in items]
    temps = spec["temperatures"].copy()
    results = {
        "panel_sha256": spec["sha256"],
        "held_out": {},
        "external": {},
        "paired": {},
    }
    for cursor, checksum in HASHES.items():
        name = "early-" + cursor
        data = json.loads((RESULT / cursor / "results.json").read_text())
        assert data["sha256"] == checksum and data["revision"] == REVISION
        assert data["adapter"] == "early/" + cursor and data["fit_n"] == 400
        assert data["raw"]["n"] == data["scaled"]["n"] == 70
        temps[name] = data["temperature"]
        results["held_out"][name] = data
    results["temperatures"] = temps
    tokens = None
    by_model = {}
    for name, t in temps.items():
        records = read(DIR / (name + ".jsonl"))
        assert [r["id"] for r in records] == ids
        digests = [r["digest"] for r in records]
        if tokens is None:
            tokens = digests
        assert tokens == digests
        logits = [r["logits"] for r in records]
        by_model[name] = {}
        results["external"][name] = {}
        for mode, temp in [("raw", 1), ("scaled", t)]:
            p = probabilities(logits, temp)
            assert p.shape == (1000, 4) and np.isfinite(p).all()
            np.testing.assert_allclose(p.sum(1), 1)
            hit = p.argmax(1) == gold
            if mode == "raw":
                original = p.argmax(1)
            else:
                np.testing.assert_array_equal(original, p.argmax(1))
            m = metrics(p, gold)
            m["errors_over_95"] = int(((~hit) & (p.max(1) > 0.95)).sum())
            print(name, mode, m)
            m["sources"] = {
                s: metrics(p[domains == s], gold[domains == s]) for s in SOURCES
            }
            results["external"][name][mode] = m
            by_model[name][mode] = outcomes(p, gold)
    for name in ["early-3512", "early-5000"]:
        for ref, mode in [
            (name, "raw"),
            ("v1", "raw"),
            ("v1", "scaled"),
            ("4008", "scaled"),
        ]:
            results["paired"][f"{name} scaled minus {ref} {mode}"] = paired(
                by_model[name]["scaled"] - by_model[ref][mode], domains
            )
    (RESULT / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    report()
