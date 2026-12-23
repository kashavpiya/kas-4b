"""Compare model-only pass costs and independently balanced slot and letter accuracy."""
import json
import math
import numpy as np

from experiments.gate4.design import read
from experiments.phase8.report import ARMS,SEEDS,sha
from experiments.phase11.report import estimate
from experiments.phase12.design import OUT,HERE,checked,KEYS,OPS,N,numeric

BUDGETS = {"one":(0,), "two":(0,2), "four":(0,1,2,3)}


def credit(probs,answer):
    best = max(probs.values())
    return float(probs[answer]==best)/sum(p==best for p in probs.values())


def combine(views):
    answer = max(views[0][0])
    acc,cost = {},{}
    for budget,shifts in BUDGETS.items():
        credits,times = [],[]
        for start in range(4):
            chosen = [views[(start+j)%4] for j in shifts]
            summed = {v:math.fsum(probs[v] for probs,_ in chosen) for v in views[0][0]}
            credits.append(credit(summed,answer))
            times.append(sum(ms for _,ms in chosen))
        acc[budget] = sum(credits)/4
        cost[budget] = times
    return acc,cost


def replay(rows,preds):
    grid = np.full((4,N,4,4),np.nan)
    views = [{} for _ in range(4*N)]
    for r,p in zip(rows,preds,strict=True):
        assert r["id"]==p["id"]
        probs = p["probs"]
        assert len(probs)==4 and all(0<=v<=1 for v in probs)
        assert abs(sum(probs)-1)<1e-5 and math.isfinite(p["ms"]) and p["ms"]>0
        by_value = {numeric(v):probs[KEYS.index(k)] for k,v in r["options"].items()}
        gold = r["gold"]
        slot = list(r["options"]).index(KEYS[gold])
        block = r["block"]
        grid[block//N,block%N,slot,gold] = credit(by_value,max(by_value))
        if r["offset"]==0:
            views[block][r["shift"]] = (by_value,p["ms"])
    assert np.isfinite(grid).all()
    outputs = [combine(view) for view in views]
    acc = {k:np.array([v[0][k] for v in outputs]).reshape(4,N) for k in BUDGETS}
    costs = {k:np.array([v[1][k] for v in outputs]) for k in BUDGETS}
    assert np.allclose(acc["one"],grid.diagonal(axis1=-2,axis2=-1).mean(axis=-1))
    return grid,acc,costs


def summarize_runs(runs):
    grid = np.stack([r[0] for r in runs])
    slots,letters = grid.mean(axis=-1),grid.mean(axis=-2)
    position = dict(slot_by_letter=grid.mean(axis=(0,1,2)).tolist(),
                    by_slot=slots.mean(axis=(0,1,2)).tolist(),
                    by_letter=letters.mean(axis=(0,1,2)).tolist(),
                    first_minus_later=estimate(slots[...,0]-slots[...,1:].mean(axis=-1)),
                    a_minus_others=estimate(letters[...,0]-letters[...,1:].mean(axis=-1)))
    acc = {k:np.stack([r[1][k] for r in runs]) for k in BUDGETS}
    budgets = {}
    for k in BUDGETS:
        times = np.stack([r[2][k] for r in runs])
        budgets[k] = dict(accuracy=estimate(acc[k]),mean_ms=float(times.mean()),
                          p95_ms=float(np.percentile(times,95)))
    contrasts = {a+"_minus_"+b:estimate(acc[a]-acc[b])
                 for a,b in (("two","one"),("four","one"),("two","four"))}
    gain = contrasts["four_minus_one"]["mean"]
    recovered = contrasts["two_minus_one"]["mean"]/gain if gain>0 else None
    ratio = budgets["two"]["mean_ms"]/budgets["four"]["mean_ms"]
    return dict(position=position,budgets=budgets,contrasts=contrasts,
                fraction_recovered=recovered,cost_ratio=ratio)


def main():
    rows = checked()
    summary,hashes = {},{}
    for arm in ARMS:
        paths = [OUT/f"{s}-{arm}.jsonl" for s in SEEDS]
        hashes[arm] = [sha(p) for p in paths]
        summary[arm] = summarize_runs([replay(rows,read(p)) for p in paths])
    t = summary["targeted"]
    advance = (t["contrasts"]["two_minus_one"]["ci95"][0]>0
               and t["contrasts"]["two_minus_four"]["ci95"][0]>=-.03 and t["cost_ratio"]<=.60)
    result = dict(seeds=SEEDS,operations=OPS,summary=summary,hashes=hashes,advance=advance)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
