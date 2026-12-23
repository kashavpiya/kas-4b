"""Replay policies on paired outputs. Random routing is integrated exactly."""
import json
import numpy as np

from experiments.gate4.design import MODES, read, digest
from experiments.phase3.report import SEEDS
from experiments.phase5.prepare import OUT, HERE, SUBJECTS, margin


def compare(first, repeat, first_ms, repeat_ms, route):
    rate = route.mean(axis=1,keepdims=True)
    delta = repeat-first
    policies = {}
    for name,acc,ms in [
        ("single",first,first_ms),
        ("direct_repeat",repeat,repeat_ms),
        ("selective",first+route*delta,first_ms+route*repeat_ms),
        ("random",first+rate*delta,first_ms+rate*repeat_ms),
    ]:
        policies[name] = dict(accuracy=float(acc.mean()),mean_ms=float(ms.mean()),
                              accuracy_by_seed=acc.mean(axis=1).tolist(),
                              mean_ms_by_seed=ms.mean(axis=1).tolist())
    return dict(policies=policies,route_rate=float(rate.mean()),rates=rate.ravel().tolist(),
                routed=int(route.sum()),repaired=int((route & (delta>0)).sum()),
                damaged=int((route & (delta<0)).sum()),
                selective_minus_random=float(((route-rate)*delta).mean()))


def bootstrap(delta,route):
    rng = np.random.default_rng(2512)
    draws = []
    for _ in range(100):
        domains = rng.integers(12,size=(100,12,1))
        items = rng.integers(10,size=(100,12,10))
        indices = (domains*10+items).reshape(100,120)
        d = delta[:,indices]
        r = route[:,indices]
        draws.extend(((r-r.mean(axis=-1,keepdims=True))*d).mean(axis=(0,2)))
    return np.quantile(draws,[.025,.975]).tolist()


def main():
    spec = json.loads((HERE/"manifest.json").read_text())
    rows = read(OUT/"rows.jsonl")
    assert digest(rows)==spec["rows_sha256"]
    assert [r["domain"] for r in rows]==[d for d in SUBJECTS for _ in range(10)]+["commonsense_qa"]*64
    gold = [list(r["questions"]["q"]["criteria"]).index(r["expected"]["q"]) for r in rows]
    results = {}
    for mode in MODES:
        runs = [read(OUT/f"q35-{seed}-{mode}.jsonl") for seed in SEEDS]
        for run in runs:
            assert [r["id"] for r in run]==spec["ids"]
            assert [r["gold"] for r in run]==gold
        for group,sl,n in [("mmlu",slice(0,120),4),("commonsense",slice(120,None),5)]:
            def extract(arm):
                records = [[r[arm] for r in run[sl]] for run in runs]
                def array(key):
                    return np.array([[v[key] for v in row] for row in records])
                probs,ms = array("probs"),array("ms")
                assert probs.shape[-1]==n and np.allclose(probs.sum(axis=-1),1)
                assert (probs>=0).all() and np.isfinite(ms).all() and (ms>0).all()
                assert np.array_equal(probs.argmax(axis=-1),array("pred"))
                return (array("pred")==gold[sl]).astype(float),ms,probs
            first,t1,p = extract("once_lastmap")
            repeat,t2,_ = extract("exact_lastmap")
            route = np.array([[margin(v)<=spec["threshold"] for v in row] for row in p])
            entry = compare(first,repeat,t1,t2,route)
            if group=="mmlu":
                entry["ci95"] = bootstrap(repeat-first,route)
            results.setdefault(group,{})[mode] = entry
    (HERE/"results.json").write_text(json.dumps(dict(seeds=SEEDS,threshold=spec["threshold"],
                                                    results=results),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
