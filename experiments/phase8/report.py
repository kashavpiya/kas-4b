"""Aggregate paired scenario gains and verify every local output."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from experiments.gate4.design import read,digest
from experiments.phase3.report import SEEDS
from experiments.phase7.generate import SKILLS

OUT = Path("work/phase8")
HERE = Path(__file__).parent
ARMS = ("starting","targeted","control")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def paired_ci(delta):
    assert delta.shape==(3,4,32)
    paired = delta.mean(axis=0)
    rng = np.random.default_rng(2512)
    ids = rng.integers(32,size=(10000,4,32))
    draws = paired[np.arange(4)[None,:,None],ids].mean(axis=(1,2))
    return np.quantile(draws,[.025,.975]).tolist()


def summarize(x):
    return dict(mean=float(x.mean()),by_seed=x.reshape(3,-1).mean(axis=1).tolist())


def arrays(records,rows):
    pairs = {}
    external = {"mmlu":[],"commonsense":[]}
    for r,p in zip(rows,records,strict=True):
        choices = list(r["questions"]["q"]["criteria"])
        gold = choices.index(r["expected"]["q"])
        probs = p["probs"]
        assert p["id"]==r["id"] and p["gold"]==gold
        assert len(probs)==len(choices) and all(0<=v<=1 for v in probs)
        assert abs(sum(probs)-1)<1e-5 and p["pred"]==probs.index(max(probs))
        ok = float(gold==p["pred"])
        if r["domain"]=="phase7":
            key = (r["skill"],r["group_id"])
            pairs.setdefault(key,{})[r["id"][-1]]=ok
        else:
            external["commonsense" if r["domain"]=="commonsense_qa" else "mmlu"].append(ok)
    matrix = np.array([[[pairs[key][j] for j in "01"] for key in sorted(pairs) if key[0]==s]
                       for s in SKILLS])
    assert matrix.shape==(4,32,2)
    assert len(external["mmlu"])==312 and len(external["commonsense"])==128
    return dict(ordinary=matrix[:,:,0],changed=matrix[:,:,1],both=matrix.prod(axis=2),
                **{k:np.array(v) for k,v in external.items()})


def main():
    plan = json.loads((HERE/"plan.json").read_text())
    assert json.loads((OUT/"plan.json").read_text())==plan
    rows = []
    for split in ("dev","phase4","phase5"):
        batch = read("work/phase7/dev.jsonl" if split=="dev" else f"work/{split}/rows.jsonl")
        assert digest(batch)==plan["inputs"][split]
        rows.extend(batch)
    data,summary,meta = {},{},{}
    log = (OUT/"queue.log").read_text()
    for arm in ARMS:
        runs = []
        for seed in SEEDS:
            d = OUT/str(seed)/arm
            status = json.loads((d/"complete.json").read_text())
            assert status["scores"]==sha(d/"scores.jsonl")
            spec = plan["seeds"][str(seed)]
            if arm=="starting":
                path = Path(f"work/gate4/q35_seed{seed}/mixed_pq/adapters.safetensors")
                assert sha(path)==status["adapter"]==spec["parent_sha256"]
            else:
                path = d/"adapters.safetensors"
                assert sha(path)==status["adapter"] and f"saved {path} {sha(path)}" in log
                assert json.loads((d/"adapter_config.json").read_text())==plan["config"]
                train = json.loads((d/"train.json").read_text())
                assert [s["step"] for s in train]==list(range(1,65))
                assert all(math.isfinite(s["loss"]+s["norm"]) for s in train)
                assert sum(s["tokens"] for s in train)==spec[arm]["tokens"]
            meta[f"{seed}/{arm}"]=status
            runs.append(arrays(read(d/"scores.jsonl"),rows))
        values = {k:np.stack([r[k] for r in runs]) for k in runs[0]}
        data[arm] = values
        summary[arm] = {k:summarize(v) for k,v in values.items()}
        summary[arm]["both_by_skill"] = dict(zip(SKILLS,values["both"].mean(axis=(0,2)).tolist()))
    contrasts = {}
    for other in ("starting","control"):
        delta = {k:v-data[other][k] for k,v in data["targeted"].items()}
        contrasts[other] = {k:summarize(v) for k,v in delta.items()}
        contrasts[other]["both"]["ci95"] = paired_ci(delta["both"])
    advance = (all(c["both"]["ci95"][0]>0 for c in contrasts.values())
               and all(contrasts["starting"][k]["mean"]>=-.02 for k in ("ordinary","mmlu","commonsense")))
    report = dict(seeds=SEEDS,summary=summary,targeted_minus=contrasts,advance=advance,hashes=meta)
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(contrasts,indent=2),advance)


if __name__=="__main__":
    main()
