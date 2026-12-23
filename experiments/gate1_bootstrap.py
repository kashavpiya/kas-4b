"""Paired bootstrap 95% intervals (10,000 resamples) for Gate 1 repeat_controls.jsonl."""
import json
import math
import random
from pathlib import Path

OUT_JSON = Path("experiments/gate1_bootstrap_2026-12-23.json")


def _metrics(rows, arm):
    n = len(rows)
    acc = sum(r[arm]["choice"] == r["gold"] for r in rows) / n
    nll = 0.0
    brier = 0.0
    pq = 0.0
    pp = 0.0
    for r in rows:
        g = r["order"].index(r["gold"])
        lp = (g - 1) % 4
        p = r[arm]["probs"]
        nll -= math.log(max(p[g], 1e-12))
        brier += sum((p[i] - (1.0 if i == g else 0.0)) ** 2 for i in range(4))
        pq += p[g]
        pp += p[lp]
    return dict(acc=acc, nll=nll / n, brier=brier / n, pq=pq / n, pp=pp / n)


def _ci(vals):
    s = sorted(vals)
    return [round(s[int(0.025 * len(s))], 4), round(s[int(0.975 * len(s))], 4)]


def run(path=Path("work/repeat_controls.jsonl"), resamples=10000, seed=2512):
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    n = len(rows)
    rng = random.Random(seed)
    contrasts = [
        ("rotated_lastmap", "exact_lastmap"),
        ("keep_letters_lastmap", "exact_lastmap"),
        ("rotated_lastmap", "keep_letters_lastmap"),
        ("exact_lastmap", "exact_raw"),
        ("indep_avg", "exact_lastmap"),
        ("indep_avg", "once_raw"),
    ]
    point = {}
    boot = {f"{a}_minus_{b}": {k: [] for k in ("acc", "nll", "brier", "pq", "pp")} for a, b in contrasts}
    for a, b in contrasts:
        ma, mb = _metrics(rows, a), _metrics(rows, b)
        point[f"{a}_minus_{b}"] = {k: round(ma[k] - mb[k], 4) for k in ma}

    for _ in range(resamples):
        sample = [rows[rng.randrange(n)] for _ in range(n)]
        cache = {}
        for a, b in contrasts:
            if a not in cache:
                cache[a] = _metrics(sample, a)
            if b not in cache:
                cache[b] = _metrics(sample, b)
            key = f"{a}_minus_{b}"
            for k in cache[a]:
                boot[key][k].append(cache[a][k] - cache[b][k])

    summary = {
        "n": n,
        "resamples": resamples,
        "seed": seed,
        "caveat": "Exploratory 48-case single-domain (When2Call) paired item bootstrap; not a multi-domain confirmatory interval.",
        "contrasts": {
            k: {m: {"diff": point[k][m], "ci95": _ci(boot[k][m])} for m in point[k]}
            for k in point
        },
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    s = run()
    print(f"Paired bootstrap ({s['resamples']} resamples, n={s['n']}):")
    for k, vals in s["contrasts"].items():
        print(f"  {k}:")
        for m in ("acc", "nll", "pq", "pp"):
            print(f"    {m:5s}: {vals[m]['diff']:+.4f}  95% CI {vals[m]['ci95']}")
