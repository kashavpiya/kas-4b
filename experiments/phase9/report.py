"""Paired transfer estimates with family and scenario resampling."""
import json
import math
import numpy as np

from experiments.gate4.design import read
from experiments.phase8.report import ARMS, SEEDS, summarize, sha
from experiments.phase9.check import checked
from experiments.phase9.design import HERE, OUT, FAMILIES, N


def interval(delta):
    assert delta.shape==(3,8,24)
    paired = delta.mean(axis=0)
    rng = np.random.default_rng(2512)
    groups = rng.integers(8,size=(10000,8,1))
    rows = rng.integers(N,size=(10000,8,N))
    draws = paired[groups,rows].mean(axis=(1,2))
    return np.quantile(draws,[.025,.975]).tolist()


def matrix(rows,preds):
    scores = np.full((8,N,2),np.nan)
    for r,p in zip(rows,preds,strict=True):
        assert r["id"]==p["id"]
        gold = list(r["questions"]["q"]["criteria"]).index(r["expected"]["q"])
        probs = p["probs"]
        assert len(probs)==4 and all(0<=x<=1 for x in probs)
        assert math.isclose(sum(probs),1,abs_tol=1e-5)
        assert p["gold"]==gold and p["pred"]==probs.index(max(probs))
        _,family,i,j = r["id"].split("-")
        assert r["skill"]==family and r["neutral"]==(int(i)>=12)
        scores[FAMILIES.index(family),int(i),int(j)]=p["pred"]==gold
    assert np.isfinite(scores).all()
    return scores


def metrics(x):
    paired = x.prod(axis=-1)
    return dict(both=paired,first=x[:,:,:,0],second=x[:,:,:,1],
                quantitative=paired[:,4:],decisions=paired[:,:4],
                neutral=paired[:,:,12:],plain=paired[:,:,:12])


def contrast(target,other):
    delta = {k:v-other[k] for k,v in target.items()}
    result = {k:summarize(v) for k,v in delta.items()}
    result["both"]["ci95"] = interval(delta["both"])
    result["both"]["leave_one_out"] = {f:float(np.delete(delta["both"],i,axis=1).mean())
                                      for i,f in enumerate(FAMILIES)}
    return result


def main():
    rows = checked()
    data,summary,hashes = {},{},{}
    for arm in ARMS:
        paths = [OUT/str(seed)/arm/"scores.jsonl" for seed in SEEDS]
        hashes[arm] = [sha(p) for p in paths]
        data[arm] = metrics(np.stack([matrix(rows,read(p)) for p in paths]))
        summary[arm] = {k:summarize(v) for k,v in data[arm].items()}
        summary[arm]["families"] = dict(zip(FAMILIES,data[arm]["both"].mean(axis=(0,2)).tolist()))
    differences = {arm:contrast(data["targeted"],data[arm]) for arm in ("starting","control")}
    advance = all(d["both"]["ci95"][0]>0 for d in differences.values()) and all(
        differences["starting"][k]["mean"]>=-.02 for k in ("first","second","quantitative"))
    result = dict(seeds=SEEDS,summary=summary,targeted_minus=differences,
                  advance=advance,score_hashes=hashes)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
