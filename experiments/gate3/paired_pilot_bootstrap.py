"""Paired bootstrap 95% CIs (10,000 resamples) from a Gate 3 paired pilot JSON with `per_item`."""
import json
import random
import sys
from pathlib import Path


def _paired_ci(deltas, B, seed):
    """Resample differences so the two observations always share the same ID."""
    if not deltas or B < 1:
        raise ValueError("Need matched observations and positive resamples")
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(B))
    return round(sum(deltas) / n, 4), [round(means[int(q * B)], 4) for q in (0.025, 0.975)]


def _boot_diff(items, key_a, key_b, B=10000, seed=2512):
    return _paired_ci([x[key_a] - x[key_b] for x in items], B, seed)


def _boot_cross(items_a, items_b, key, B=10000, seed=2512):
    def index(rows):
        by_id = {x["id"]: x for x in rows}
        if len(by_id) != len(rows):
            raise ValueError("Duplicate item IDs")
        return by_id

    a, b = index(items_a), index(items_b)
    if a.keys() != b.keys():
        raise ValueError("Mismatched evaluation IDs")
    deltas = [a[i][key] - b[i][key] for i in sorted(a) if key in a[i] and key in b[i]]
    return len(deltas), *_paired_ci(deltas, B, seed)


def analyze(path):
    raw = json.loads(Path(path).read_text())
    d = raw["results"] if "results" in raw else raw
    base_pi = d["base_eval"]["per_item"]
    eq_pi = d["exact_qq"]["eval"]["per_item"]
    mp_pi = d["mixed_pq"]["eval"]["per_item"]
    out = {"within_model": {}, "mixed_pq_minus_exact_qq": {}}
    for tag, pi in (("base", base_pi), ("exact_qq", eq_pi), ("mixed_pq", mp_pi)):
        m = [x for x in pi if all(k in x for k in ("o", "e", "r", "k"))]
        out["within_model"][tag] = {
            "n": len(m),
            "r_minus_e": _boot_diff(m, "r", "e"),
            "k_minus_e": _boot_diff(m, "k", "e"),
            "r_minus_k": _boot_diff(m, "r", "k"),
            "e_minus_o": _boot_diff(m, "e", "o"),
        }
    for key in ("o", "e", "r", "k", "pq_r", "pp_r"):
        n, pt, ci = _boot_cross(mp_pi, eq_pi, key)
        out["mixed_pq_minus_exact_qq"][key] = {"n": n, "diff": pt, "ci95": ci}
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(sys.argv[1]), indent=2))
