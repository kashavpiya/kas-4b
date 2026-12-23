"""Paired accuracy, position checks and latency on conventional source order."""
import json
import math
import numpy as np

from experiments.gate4.design import read
from experiments.phase8.report import ARMS,SEEDS,sha,summarize
from experiments.phase14.design import OUT,HERE,MODES,LAYOUTS,SUBJECTS,N,checked


def reconstruct(rows,preds):
    acc = np.full((2,2,len(SUBJECTS)*N),np.nan)
    ms,tokens = np.empty_like(acc),np.empty_like(acc)
    for r,p in zip(rows,preds,strict=True):
        assert p["id"]==r["id"]
        probs = p["probs"]
        assert len(probs)==4 and all(0<=v<=1 for v in probs)
        assert math.isclose(sum(probs),1,abs_tol=1e-5)
        assert math.isfinite(p["ms"]) and p["ms"]>0 and 0<p["tokens"]<=2048
        idx = (MODES.index(r["mode"]),LAYOUTS.index(r["layout"]),r["index"])
        acc[idx] = probs.index(max(probs))==r["gold"]
        ms[idx],tokens[idx] = p["ms"],p["tokens"]
    assert np.isfinite(acc).all()
    return acc,ms,tokens


def interval(delta):
    n = len(SUBJECTS)
    assert delta.shape==(len(SEEDS),n*N)
    paired = delta.mean(axis=0).reshape(n,N)
    rng = np.random.default_rng(2512)
    groups = rng.integers(n,size=(10000,n,1))
    items = rng.integers(N,size=(10000,n,N))
    draws = paired[groups,items].mean(axis=(1,2))
    return np.quantile(draws,[.025,.975]).tolist()


def compare(acc,ms,tokens,first):
    result = {}
    for j,layout in enumerate(LAYOUTS):
        a = acc[:,j]
        result[layout] = dict(accuracy=summarize(a),first=summarize(a[:,first]),
                              later=summarize(a[:,~first]),mean_ms=float(ms[:,j].mean()),
                              p95_ms=float(np.percentile(ms[:,j],95)),mean_tokens=float(tokens[:,j].mean()))
    delta = acc[:,1]-acc[:,0]
    result["lines_minus_inline"] = dict(**summarize(delta),ci95=interval(delta),
        first=summarize(delta[:,first]),later=summarize(delta[:,~first]),
        repairs=int((delta>0).sum()),regressions=int((delta<0).sum()),
        time_ratio=float(ms[:,1].mean()/ms[:,0].mean()),
        by_subject=dict(zip(SUBJECTS,delta.reshape(3,-1,N).mean(axis=(0,2)).tolist())))
    return result


def decision(target):
    a,b = [target[m]["lines_minus_inline"] for m in MODES]
    return dict(single_gain=a["ci95"][0]>0,first=a["first"]["mean"]>=0,
                later=a["later"]["mean"]>=0,repeated=b["mean"]>=0,
                latency=max(a["time_ratio"],b["time_ratio"])<=1.10)


def main():
    rows = checked()
    items = read(OUT/"items.jsonl")
    assert [r["domain"] for r in items]==[s for s in SUBJECTS for _ in range(N)]
    first = np.array([r["expected"]["q"]=="A" for r in items])
    results,hashes = {},{}
    for arm in ARMS:
        paths = [OUT/f"{s}-{arm}.jsonl" for s in SEEDS]
        hashes[arm] = [sha(p) for p in paths]
        runs = [reconstruct(rows,read(p)) for p in paths]
        acc,ms,tokens = [np.stack(v) for v in zip(*runs)]
        results[arm] = {m:compare(acc[:,i],ms[:,i],tokens[:,i],first) for i,m in enumerate(MODES)}
    checks = decision(results["targeted"])
    result = dict(seeds=SEEDS,first_count=int(first.sum()),checks=checks,advance=all(checks.values()),
                  results=results,hashes=hashes)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
