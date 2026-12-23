"""Reconstruct balanced accuracy by layout, family, seed, physical slot and letter."""
import json
import math
import numpy as np

from experiments.phase8.report import ARMS, SEEDS, summarize, sha
from experiments.phase12.report import credit
from experiments.phase13.design import HERE, OUT, FAMILIES, N, LAYOUTS, KEYS, checked, read


def reconstruct(rows,preds):
    acc = np.full((3,8,N,4,4),np.nan)
    ms,tokens = np.empty_like(acc),np.empty_like(acc)
    for r,p in zip(rows,preds,strict=True):
        assert r["id"]==p["id"]
        probs = p["probs"]
        assert len(probs)==4 and all(0<=v<=1 for v in probs)
        assert math.isclose(sum(probs),1,abs_tol=1e-5)
        assert math.isfinite(p["ms"]) and p["ms"]>0 and 0<p["tokens"]<=2048
        slot = list(r["options"]).index(KEYS[r["gold"]])
        idx = (LAYOUTS.index(r["layout"]),FAMILIES.index(r["family"]),r["block"]%N,slot,r["gold"])
        acc[idx] = credit(dict(enumerate(probs)),r["gold"])
        ms[idx],tokens[idx] = p["ms"],p["tokens"]
    assert np.isfinite(acc).all()
    return acc,ms,tokens


def estimate(x):
    assert x.shape[0]==3 and x.shape[-1]==N and x.shape[1] in (4,8)
    paired = x.mean(axis=0)
    k = len(paired)
    idx = np.random.default_rng(2512).integers(N,size=(10000,k,N))
    draws = paired[np.arange(k)[None,:,None],idx].mean(axis=(1,2))
    return dict(**summarize(x),ci95=np.quantile(draws,[.025,.975]).tolist())


def metrics(a):
    by_slot = a.mean(axis=-1)
    return dict(overall=by_slot.mean(axis=-1),first=by_slot[...,0],
                later=by_slot[...,1:].mean(axis=-1),
                conventional=a.diagonal(axis1=-2,axis2=-1).mean(axis=-1))


def analyze(acc,ms,tokens):
    result = {}
    for name,part in [("all",slice(None)),("numerical",slice(0,4)),("verbal",slice(4,8))]:
        entry = {}
        base = metrics(acc[:,0,part])
        for j,layout in enumerate(LAYOUTS):
            a = acc[:,j,part]
            times = ms[:,j,part]
            vals = metrics(a)
            entry[layout] = dict(accuracy={k:estimate(v) for k,v in vals.items()},
                minus_inline={k:estimate(v-base[k]) for k,v in vals.items()} if j else {},
                by_slot=a.mean(axis=(0,1,2,4)).tolist(),by_letter=a.mean(axis=(0,1,2,3)).tolist(),
                by_family={f:dict(first=float(vals["first"][:,i].mean()),
                                  overall=float(vals["overall"][:,i].mean()))
                           for i,f in enumerate(FAMILIES[part])},
                mean_ms=float(times.mean()),p95_ms=float(np.percentile(times,95)),
                mean_tokens=float(tokens[:,j,part].mean()))
        result[name] = entry
    return result


def decision(t):
    full = t["all"]
    delta = full["boundary"]["minus_inline"]
    return dict(first_gain=delta["first"]["ci95"][0]>0,
                conventional=delta["conventional"]["mean"]>=0,
                numerical=t["numerical"]["boundary"]["minus_inline"]["overall"]["mean"]>=0,
                verbal=t["verbal"]["boundary"]["minus_inline"]["overall"]["mean"]>=0,
                latency=full["boundary"]["mean_ms"]<=1.1*full["inline"]["mean_ms"])


def main():
    rows = checked()
    results,hashes = {},{}
    for arm in ARMS:
        paths = [OUT/f"{s}-{arm}.jsonl" for s in SEEDS]
        hashes[arm] = [sha(p) for p in paths]
        runs = [reconstruct(rows,read(p)) for p in paths]
        results[arm] = analyze(*(np.stack(v) for v in zip(*runs)))
    checks = decision(results["targeted"])
    result = dict(seeds=SEEDS,checks=checks,advance=all(checks.values()),results=results,hashes=hashes)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
