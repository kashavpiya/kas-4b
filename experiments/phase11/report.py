"""Measure correctness and semantic consistency across cyclic shifts."""
from itertools import combinations
import json
import math
import numpy as np

from experiments.gate4.design import digest,read
from experiments.phase8.report import ARMS, SEEDS, summarize, sha
from experiments.phase11.design import HERE,OUT,OPS,FORMATS,N,KEYS,checked,numeric


def reconstruct(rows,preds):
    lookup = {p["id"]:p for p in preds}
    assert len(lookup)==len(preds)==len(rows)
    assert set(lookup)=={digest(r["questions"]) for r in rows}
    chosen = np.zeros((3,4,N,4),dtype=int)
    correct = np.zeros_like(chosen,dtype=float)
    # Index by correct position, which occurs once per set in each display.
    for r in rows:
        p = lookup[digest(r["questions"])]
        probs = p["probs"]
        assert len(probs)==4 and all(0<=v<=1 for v in probs)
        assert math.isclose(sum(probs),1,abs_tol=1e-5)
        opts = list(r["questions"]["q"]["criteria"].values())
        vals = list(map(numeric,opts))
        assert p["pred"]==probs.index(max(probs))
        assert p["gold"]==vals.index(max(vals))
        idx = (FORMATS.index(r["view"]),OPS.index(r["operation"]),r["block"]%N,p["gold"])
        chosen[idx] = vals[p["pred"]]
        correct[idx] = float(p["pred"]==p["gold"])
    assert (chosen>0).all()
    return chosen,correct


def metrics(chosen,correct):
    stable = (chosen==chosen[...,:1]).all(axis=-1)
    all_right = correct.min(axis=-1)
    assert (all_right<=stable).all()
    disagreement = np.mean([chosen[...,i]!=chosen[...,j] for i,j in combinations(range(4),2)],axis=0)
    return dict(accuracy=correct.mean(axis=-1),all_correct=all_right,stable=stable.astype(float),
                stable_wrong=stable-all_right,disagreement=disagreement)


def estimate(x):
    assert x.shape==(3,4,N)
    paired = x.mean(axis=0)
    indices = np.random.default_rng(2512).integers(N,size=(10000,4,N))
    draws = paired[np.arange(4)[None,:,None],indices].mean(axis=(1,2))
    return dict(**summarize(x),ci95=np.quantile(draws,[.025,.975]).tolist(),
                by_operation=dict(zip(OPS,x.mean(axis=(0,2)).tolist())))


def main():
    rows = checked()
    summary,contrasts,hashes = {},{},{}
    for arm in ARMS:
        paths = [OUT/str(s)/arm/"scores.jsonl" for s in SEEDS]
        hashes[arm] = [sha(p) for p in paths]
        runs = [reconstruct(rows,read(p)) for p in paths]
        chosen,correct = (np.stack(x) for x in zip(*runs))
        values = metrics(chosen,correct)
        summary[arm] = {}
        for i,fmt in enumerate(FORMATS):
            entry = {k:estimate(x[:,i]) for k,x in values.items()}
            entry["by_gold"] = dict(zip(KEYS,correct[:,i].mean(axis=(0,1,2)).tolist()))
            summary[arm][fmt] = entry
        contrasts[arm] = {FORMATS[i]+"_minus_"+FORMATS[j]:
                          {k:estimate(x[:,i]-x[:,j]) for k,x in values.items()}
                          for i,j in ((1,0),(2,0),(2,1))}
    result = dict(seeds=SEEDS,summary=summary,contrasts=contrasts,hashes=hashes)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
