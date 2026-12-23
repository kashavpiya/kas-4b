"""Locked local continuation queue. Preserve all earlier experiments."""
import fcntl
import json
import time

from experiments.gate3.core import build_eval_arms
from experiments.gate4.hybrid import enable_training
from experiments.gate4.run import (mx, nn, load, tree_flatten, linear_to_lora_layers,
                                   grad_checkpoint, checksum)
from experiments.phase8.preflight import (OUT, HERE, ROOT, CONFIG, SEEDS, ARMS, prepare,
                                           parent, read, base, alphabet, render)


def note(text):
    line = time.strftime("%Y-%m-%d %H:%M UTC",time.gmtime())+" · "+text
    print(line,flush=True)
    with open("PROGRESS.md","a") as f:
        print("-",line,file=f)


def restore(model,path):
    weights = mx.load(str(path))
    assert weights.keys()==dict(tree_flatten(model.trainable_parameters())).keys()
    assert all(mx.all(mx.isfinite(v)).item() for v in weights.values())
    model.load_weights(list(weights.items()),strict=False)
    model.eval()
    return weights


def score(model,head,inputs,folder,path):
    restore(model,path)
    dest = folder/"scores.jsonl"
    tmp = dest.with_suffix(".tmp")
    def predict(ids,n):
        logits = (model.model(mx.array([ids]))[0,-1] @ head[:n].T).astype(mx.float32)
        probs = mx.softmax(logits).tolist()
        assert abs(sum(probs)-1)<1e-5
        return probs
    if not dest.exists():
        with tmp.open("w") as f:
            for i,(key,ids,n,y) in enumerate(inputs):
                probs = predict(ids,n)
                print(json.dumps(dict(id=key,gold=y,pred=probs.index(max(probs)),probs=probs)),file=f,flush=True)
                if (i+1)%200==0:
                    print(folder,"scored",i+1,flush=True)
        tmp.replace(dest)
    rows = read(dest)
    assert [(r["id"],r["gold"]) for r in rows]==[(key,y) for key,_,_,y in inputs]
    assert rows[0]["probs"]==predict(inputs[0][1],inputs[0][2])


def main():
    enable_training()
    mx.set_cache_limit(1<<30)
    model,tok = load(str(ROOT/"base35"),lazy=True)
    sets,plan,tasks = prepare(tok)
    assert plan==json.loads((HERE/"plan.json").read_text())
    local = OUT/"plan.json"
    if local.exists():
        assert json.loads(local.read_text())==plan
    else:
        local.write_text(json.dumps(plan))
    nn.quantize(model,group_size=64,bits=4,class_predicate=lambda p,m:isinstance(m,nn.Linear))
    mx.eval(model.parameters())
    labels,codes = alphabet(tok)
    head = model.model.embed_tokens.weight[mx.array(codes)]
    model.freeze()
    linear_to_lora_layers(model,32,CONFIG["lora_parameters"])
    mx.eval(head,model.trainable_parameters())
    inputs = []
    for split in ("dev","phase4","phase5"):
        for row in sets[split]:
            a = build_eval_arms(row,labels,seed=2512)
            ids = tok.encode(render(tok,a["once_lastmap"]),add_special_tokens=False)
            assert len(ids)<=2048
            inputs.append((row["id"],ids,a["n_opts"],a["target_idx_q"]))
    assert len(set(x[0] for x in inputs))==len(inputs)==696
    grad_checkpoint(model.layers[0])
    base.CONFIG = CONFIG
    for seed in SEEDS:
        base.OUT = OUT/str(seed)
        base.OUT.mkdir(exist_ok=True)
        initial = restore(model,parent(seed))
        for arm in ("starting",*ARMS):
            folder = base.OUT/arm
            folder.mkdir(exist_ok=True)
            path = parent(seed) if arm=="starting" else folder/"adapters.safetensors"
            if (folder/"complete.json").exists():
                status = json.loads((folder/"complete.json").read_text())
                assert status==dict(adapter=checksum(path),scores=checksum(folder/"scores.jsonl"))
                continue
            if arm!="starting":
                note(f"Phase 8 {seed} {arm} training from verified mixed parent.")
                mx.random.seed(seed)
                base.fit(arm,model,head,tasks[seed,arm],initial)
                train = json.loads((folder/"train.json").read_text())
                assert len(train)==64 and sum(v["tokens"] for v in train)==plan["seeds"][str(seed)][arm]["tokens"]
                assert checksum(parent(seed))==plan["seeds"][str(seed)]["parent_sha256"]
            note(f"Phase 8 {seed} {arm} scoring 696 items.")
            score(model,head,inputs,folder,path)
            if arm=="starting":
                old = sum([read(f"work/{p}/q35-{seed}-mixed_pq.jsonl") for p in ("phase4","phase5")],[])
                scores = read(folder/"scores.jsonl")[256:]
                assert all(r["id"]==s["id"] and r["probs"]==s["once_lastmap"]["probs"]
                           for r,s in zip(scores,old,strict=True))
            status = dict(adapter=checksum(path),scores=checksum(folder/"scores.jsonl"))
            tmp = folder/"complete.tmp"
            tmp.write_text(json.dumps(status))
            tmp.replace(folder/"complete.json")
            note(f"Phase 8 {seed} {arm} complete, 696 scores verified.")
    note("Phase 8 serial queue finished.")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
