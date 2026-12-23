"""Aggregate matched probes with common numeric blocks kept paired."""
import json
import math
import numpy as np

from experiments.gate4.design import digest,read
from experiments.phase8.report import ARMS, SEEDS, summarize, sha
from experiments.phase10.design import HERE,OUT,OPS,VIEWS,N,KEYS
from experiments.phase10.check import checked,length

CONTRASTS = (("supplied","largest"),("copy","calculate"),("smallest","largest"),
             ("noise","largest"),("rotate","largest"),("units","supplied"))


def estimate(values):
    assert values.shape==(3,4,N)
    block = values.mean(axis=(0,1))
    draws = np.random.default_rng(2512).choice(block,size=(10000,N)).mean(axis=1)
    return dict(**summarize(values),ci95=np.quantile(draws,[.025,.975]).tolist(),
                by_operation=dict(zip(OPS,values.mean(axis=(0,2)).tolist())))


def reconstruct(rows,preds):
    lookup = {p["id"]:p for p in preds}
    assert len(lookup)==len(preds)==552
    assert set(lookup)=={digest(r["questions"]) for r in rows}
    arrays = {v:np.full((4,N),np.nan) for v in VIEWS}
    chosen = {v:np.empty((4,N),dtype=object) for v in ("largest","rotate","noise","smallest")}
    for r in rows:
        p = lookup[digest(r["questions"])]
        probs = p["probs"]
        assert len(probs)==4 and all(0<=x<=1 for x in probs) and math.isclose(sum(probs),1,abs_tol=1e-5)
        assert probs.index(max(probs))==p["pred"] and KEYS[p["gold"]]==r["expected"]["q"]
        idx = OPS.index(r["operation"]),r["block"]
        v = r["view"]
        arrays[v][idx] = p["pred"]==p["gold"]
        if v in chosen:
            chosen[v][idx] = length(r["questions"]["q"]["criteria"][KEYS[p["pred"]]])
    assert all(np.isfinite(a).all() for a in arrays.values())
    for v in ("rotate","noise","smallest"):
        arrays[v+"_changed_choice"] = (chosen[v]!=chosen["largest"]).astype(float)
    arrays["both_directions_correct"] = arrays["largest"]*arrays["smallest"]
    return arrays


def main():
    rows = checked()
    summary,contrasts,hashes = {},{},{}
    for arm in ARMS:
        paths = [OUT/str(seed)/arm/"scores.jsonl" for seed in SEEDS]
        hashes[arm] = [sha(p) for p in paths]
        runs = [reconstruct(rows,read(p)) for p in paths]
        values = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
        summary[arm] = {k:estimate(v) for k,v in values.items()}
        contrasts[arm] = {f"{a}_minus_{b}":estimate(values[a]-values[b]) for a,b in CONTRASTS}
    result = dict(seeds=SEEDS,summary=summary,contrasts=contrasts,hashes=hashes)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
