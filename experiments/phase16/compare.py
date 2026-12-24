"""Report paired results using frozen temperatures on both fresh item panels."""

import json

import numpy as np

from experiments.phase16.calibrate import OUT, metrics, read, scale


def report():
    panels = [OUT, OUT / "extra"]
    temps = json.loads((OUT / "temperatures.json").read_text())
    rows = [r for d in panels for r in read(d / "fresh.jsonl")]
    assert len(rows) == len({r["id"] for r in rows}) == 470
    for f in ["phase3/rows", "phase4/rows", "phase5/rows", "phase15/items"]:
        assert not {r["id"] for r in rows}.intersection(
            r["id"] for r in read("work/" + f + ".jsonl")
        )
    g = np.array(["ABCD".index(r["expected"]["q"]) for r in rows])
    results = {}
    for name, t in temps.items():
        p = np.array(
            [r for d in panels for r in json.loads((d / (name + ".json")).read_text())]
        )
        assert p.shape == (len(rows), 4)
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
        q = scale(p, t)
        assert np.array_equal(p.argmax(1), q.argmax(1))
        results[name] = {
            "temperature": t,
            "raw": metrics(p, g),
            "scaled": metrics(q, g),
        }
        # Secondary diagnostic only. Never fit the held-out subject.
        domains = np.array([r["domain"] for r in rows])
        values = np.geomspace(0.5, 30, 501)
        logits = np.log(np.maximum(p, 1e-40))
        losses = np.array(
            [
                np.log(np.exp(logits / t).sum(1)) - logits[np.arange(len(g)), g] / t
                for t in values
            ]
        )
        pred = np.empty_like(p)
        fits = []
        for d in sorted(set(domains)):
            mask = domains == d
            temp = values[losses[:, ~mask].mean(1).argmin()]
            pred[mask] = scale(p[mask], temp)
            fits.append(float(temp))
        results[name]["leave_subject_out"] = metrics(pred, g)
        results[name]["temperature_range"] = [min(fits), max(fits)]
    print(json.dumps(results, indent=2))
    (OUT / "combined.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    report()
