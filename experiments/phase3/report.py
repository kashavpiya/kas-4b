"""Compute descriptive summaries and paired, two-level bootstrap intervals."""
import json
from pathlib import Path

import numpy as np

from experiments.gate4.design import MODES, digest, read
from experiments.phase3.prepare import OUT, SUBJECTS

SEEDS = (2512,2513,2514)
ARMS = ("once_raw","exact_lastmap","rotated_lastmap")
HERE = Path(__file__).parent


def interval(values):
    """Rows are domains, columns are seed-averaged paired item differences."""
    rng = np.random.default_rng(2512)
    d,n = values.shape
    subjects = rng.integers(d,size=(10000,d,1))
    items = rng.integers(n,size=(10000,d,n))
    draws = values[subjects,items].mean(axis=(1,2))
    return np.quantile(draws,[0.025,0.975]).tolist()


def metrics(rows):
    out = {}
    for short,key in zip(("once","exact","rotated"),ARMS):
        arms = [r[key] for r in rows]
        probs = np.array([a["probs"] for a in arms])
        gold = np.array([r["gold"] for r in rows])
        assert np.isfinite(probs).all() and np.allclose(probs.sum(axis=1),1)
        assert np.array_equal(probs.argmax(axis=1),[a["pred"] for a in arms])
        out[short] = (probs.argmax(axis=1)==gold).astype(float)
        out[short+"_brier"] = ((probs-np.eye(probs.shape[1])[gold])**2).sum(axis=1)
        out[short+"_ms"] = np.array([a["ms"] for a in arms])
    out["both_correct"] = out["exact"]*out["rotated"]
    out["agreement"] = np.array([float(r[ARMS[1]]["pred"]==r[ARMS[2]]["pred"]) for r in rows])
    out["stale"] = np.array([float(r[ARMS[2]]["pred"]==r["old"]) for r in rows])
    return out


def summarize(data):
    summary = {}
    for k,v in data.items():
        if k.endswith("_ms"):
            summary[k] = dict(zip(("p50","p95"),np.percentile(v,[50,95]).tolist()))
        else:
            summary[k] = dict(mean=float(v.mean()),by_seed=v.mean(axis=(1,2)).tolist(),
                              by_domain=v.mean(axis=(0,2)).tolist())
    return summary


def main():
    rows = read(OUT/"rows.jsonl")
    assert digest(rows)==json.loads((HERE/"manifest.json").read_text())["rows_sha256"]
    reference = None
    results = {}
    for group,domains in (("mmlu",SUBJECTS),("commonsense",["commonsense_qa"])):
        result = dict(domains=domains)
        results[group] = result
        for name in ("q3","q35"):
            data = {}
            for mode in MODES:
                seeds = []
                for seed in SEEDS:
                    pred = read(OUT/f"{name}-{seed}-{mode}.jsonl")
                    assert [(r["id"],r["domain"]) for r in pred]==[(r["id"],r["domain"]) for r in rows]
                    maps = [(r["gold"],r["old"]) for r in pred]
                    if reference is None:
                        reference = maps
                    assert maps==reference and all(a!=b for a,b in maps)
                    selected = [r for r in pred if r["domain"] in domains]
                    assert [r["domain"] for r in selected]==[d for d in domains for _ in range(16)]
                    seeds.append(metrics(selected))
                data[mode] = {k:np.stack([s[k] for s in seeds]).reshape(3,len(domains),16) for k in seeds[0]}
            contrasts = {}
            for k in ("exact","rotated","once","stale","agreement","both_correct"):
                delta = data["mixed_pq"][k]-data["exact_qq"][k]
                paired = delta.mean(axis=0)
                contrast = summarize({k:delta})[k]
                if group=="mmlu":
                    contrast["ci95"] = interval(paired)
                    contrast["leave_one_out"] = [float(np.delete(paired,i,axis=0).mean()) for i in range(len(domains))]
                contrasts[k] = contrast
            result[name] = {mode:summarize(data[mode]) for mode in MODES}
            result[name]["mixed_minus_exact"] = contrasts
    def rank(pair):
        name,mode = pair
        entry = results["mmlu"][name][mode]
        return (-entry["exact"]["mean"],-entry["rotated"]["mean"],entry["exact_ms"]["p50"])
    order = sorted([(n,m) for n in ("q3","q35") for m in MODES],key=rank)
    (HERE/"results.json").write_text(json.dumps(dict(seeds=SEEDS,ranking=order,results=results),
                                               indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
