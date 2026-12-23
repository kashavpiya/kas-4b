"""Post hoc diagnostic, using existing scores only. Align physical lengths before averaging."""
import json
import math
from collections import defaultdict

from experiments.gate4.design import digest,read
from experiments.phase8.report import ARMS,SEEDS
from experiments.phase11.design import HERE,OUT,FORMATS,checked,numeric


def combine(rows,lookup):
    summed = defaultdict(list)
    for row in rows:
        probs = lookup[digest(row["questions"])]
        options = row["questions"]["q"]["criteria"].values()
        for option,p in zip(options,probs,strict=True):
            summed[numeric(option)].append(p)
    assert len(summed)==4 and all(len(v)==4 for v in summed.values())
    scores = {k:math.fsum(v)/4 for k,v in summed.items()}
    winners = [k for k,v in scores.items() if v==max(scores.values())]
    return float(max(scores) in winners)/len(winners), len(winners)>1


def main():
    groups = defaultdict(list)
    for r in checked():
        groups[r["view"],r["block"]].append(r)
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for seed in SEEDS:
            lookup = {p["id"]:p["probs"] for p in read(OUT/str(seed)/arm/"scores.jsonl")}
            for fmt in FORMATS:
                entry = result[arm].setdefault(fmt,dict(by_seed=[],ties=0))
                scores,ties = zip(*(combine(groups[fmt,b],lookup) for b in range(48)))
                entry["by_seed"].append(sum(scores)/48)
                entry["ties"]+=sum(ties)
        for entry in result[arm].values():
            entry["mean"] = sum(entry["by_seed"])/3
    (HERE/"ensemble.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
