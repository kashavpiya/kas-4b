"""Paired, stratified estimates on the frozen local validation comparison."""

import json

import numpy as np

from experiments.phase16.calibrate import metrics
from experiments.phase16.headtohead import DIR, SEED, SOURCES, read, sha


def probabilities(logits, temperature):
    z = np.asarray(logits, dtype=float) / temperature
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def interval(delta, domain):
    rng = np.random.default_rng(SEED)
    samples = np.zeros((10000, delta.shape[1]))
    for key in SOURCES:
        v = delta[domain == key]
        for i in range(0, 10000, 250):
            samples[i : i + 250] += v[rng.integers(len(v), size=(250, len(v)))].sum(1)
    return np.percentile(samples / len(domain), [2.5, 97.5], axis=0).T


def report():
    spec = json.loads((DIR / "manifest.json").read_text())
    assert spec["sha256"] == sha(DIR / "items.jsonl")
    rows = read(DIR / "items.jsonl")
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len({r["group"] for r in rows}) == len(rows) == 1000
    domain = np.array([r["domain"] for r in rows])
    gold = np.array(["ABCD".index(r["expected"]["q"]) for r in rows])
    result = {"manifest": spec, "metrics": {}, "latency_ms": {}}
    stats = {}
    tokens = None
    for model in ["v1", "4008"]:
        raw = read(DIR / (model + ".jsonl"))
        assert [r["id"] for r in raw] == ids
        hashes = [r["digest"] for r in raw]
        if tokens is None:
            tokens = hashes
        else:
            assert tokens == hashes, "Tokenizer mismatch"
        times = np.array([r["ms"] for r in raw])
        result["latency_ms"][model] = {
            "mean": times.mean(),
            "median": np.median(times),
            "p95": np.percentile(times, 95),
        }
        logits = [r["logits"] for r in raw]
        for mode, t in [("raw", 1), ("calibrated", spec["temperatures"][model])]:
            p = probabilities(logits, t)
            np.testing.assert_allclose(p.sum(1), 1)
            hit = p.argmax(1) == gold
            if mode == "raw":
                original = hit
            else:
                assert np.array_equal(hit, original)
            key = model + "_" + mode
            y = p[np.arange(len(p)), gold]
            stats[key] = np.column_stack(
                [hit.astype(float) * 100, -np.log(y), (p * p).sum(1) - 2 * y + 1]
            )
            m = metrics(p, gold)
            m["accuracy"] = float(hit.mean())
            m["wrong_above_95"] = int(((~hit) & (p.max(1) > 0.95)).sum())
            m["by_source"] = {
                s: metrics(p[domain == s], gold[domain == s]) for s in SOURCES
            }
            result["metrics"][key] = m
            print(key, {k: round(v, 5) for k, v in m.items() if k != "by_source"})
            print({s: m["by_source"][s]["correct"] for s in SOURCES})
    delta = stats["4008_calibrated"] - stats["v1_calibrated"]
    result["v2_minus_v1"] = {
        name: {"estimate": v, "interval95": ci.tolist()}
        for name, v, ci in zip(
            ["accuracy_pp", "log_loss", "brier"],
            delta.mean(0),
            interval(delta, domain),
            strict=True,
        )
    }
    result["v2_only_correct"] = int((delta[:, 0] > 0).sum())
    result["v1_only_correct"] = int((delta[:, 0] < 0).sum())
    print(result["v2_minus_v1"], result["latency_ms"])
    (DIR / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    report()
