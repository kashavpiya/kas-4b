"""Resolve the frozen training schedule and verify parent adapter identities."""
import json
import random
from pathlib import Path

from experiments.gate3.core import build_train_messages
from experiments.gate4 import run as base
from experiments.gate4.design import read, digest, ROOT
from experiments.gate4.replication import SEEDS, folder
from kas_engine.prompts import render, alphabet

OUT = Path("work/phase8")
HERE = Path(__file__).parent
ARMS = ("targeted","control")
CONFIG = dict(base.CONFIG,num_layers=32)


def parent(seed):
    return folder("q35",seed)/"mixed_pq"/"adapters.safetensors"


def data():
    spec = json.loads((HERE.parent/"phase7/manifest.json").read_text())
    sets = {k:read(f"work/phase7/{k}.jsonl") for k in (*ARMS,"dev")}
    for k,rows in sets.items():
        assert digest(rows)==spec[k]["sha256"]
    for phase in ("phase4","phase5"):
        rows = read(f"work/{phase}/rows.jsonl")
        assert digest(rows)==json.loads((HERE.parent/phase/"manifest.json").read_text())["rows_sha256"]
        sets[phase] = rows
    return sets


def schedule(rows,seed,tok,labels):
    order = list(range(len(rows)))
    random.Random(f"phase8-order-{seed}").shuffle(order)
    rng = random.Random(f"phase8-map-{seed}")
    samples = []
    for i in order:
        msg,y,n,mixed,_ = build_train_messages(rows[i],labels,rng,"mixed_pq")
        ids = tok.encode(render(tok,msg),add_special_tokens=False)
        assert n==4 and len(ids)<=1792
        samples.append((ids,y,n,mixed))
    return samples,order


def prepare(tok):
    sets = data()
    labels,_ = alphabet(tok)
    report = json.loads((HERE.parent/"gate4_replication.json").read_text())
    plan = dict(config=CONFIG,inputs={k:digest(v) for k,v in sets.items()},seeds={})
    tasks = {}
    for seed in SEEDS:
        path = parent(seed)
        sha = base.checksum(path)
        assert sha==report["checkpoints"][f"q35-{seed}"]["mixed_pq"]["sha256"]
        assert json.loads((path.parent/"adapter_config.json").read_text())==CONFIG
        entry = dict(parent_sha256=sha)
        plan["seeds"][str(seed)] = entry
        for arm in ARMS:
            samples,order = schedule(sets[arm],seed,tok,labels)
            assert len(samples)==1024
            pairing = [(sets[arm][i]["group_id"],sets[arm][i]["id"][-1],s[3]) for i,s in zip(order,samples)]
            assert entry.setdefault("pairing",digest(pairing))==digest(pairing)
            entry[arm] = dict(sha256=digest(samples),tokens=sum(len(s[0]) for s in samples),
                              rotations=sum(s[3] for s in samples))
            tasks[seed,arm] = samples
    return sets,plan,tasks


if __name__=="__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT/"base35"),local_files_only=True)
    _,plan,_ = prepare(tok)
    path = HERE/"plan.json"
    if path.exists() and json.loads(path.read_text())!=plan:
        raise ValueError("Frozen plan changed")
    path.write_text(json.dumps(plan,indent=2)+"\n")
