"""Evaluate the frozen Phase 8 parents and children without updating weights."""
import fcntl
import json

import time
from experiments.phase8.preflight import ROOT, CONFIG, parent, alphabet, render
from experiments.phase8.run import mx, nn, load, linear_to_lora_layers, restore, checksum, note
from experiments.phase8.report import ARMS,SEEDS
from experiments.phase13.design import HERE,OUT,checked,messages,KEYS
from experiments.gate4.design import read


def main():
    rows = checked()
    spec = json.loads((HERE.parent/"phase8/results.json").read_text())["hashes"]
    paths = {}
    for seed in SEEDS:
        for arm in ARMS:
            path = parent(seed) if arm=="starting" else OUT.parent/"phase8"/str(seed)/arm/"adapters.safetensors"
            assert checksum(path)==spec[f"{seed}/{arm}"]["adapter"]
            assert json.loads((path.parent/"adapter_config.json").read_text())==CONFIG
            paths[seed,arm] = path
    mx.set_cache_limit(1<<30)
    model,tok = load(str(ROOT/"base35"),lazy=True)
    nn.quantize(model,group_size=64,bits=4,class_predicate=lambda p,m:isinstance(m,nn.Linear))
    mx.eval(model.parameters())
    labels,codes = alphabet(tok)
    head = model.model.embed_tokens.weight[mx.array(codes)]
    model.freeze()
    linear_to_lora_layers(model,32,CONFIG["lora_parameters"])
    mx.eval(head,model.trainable_parameters())
    assert labels[:4]==list(KEYS)
    inputs = []
    for row in rows:
        ids = tok.encode(render(tok,messages(row)),add_special_tokens=False)
        assert len(ids)<=2048
        inputs.append((row,ids))

    def predict(ids):
        x = mx.array([ids])
        mx.eval(x)
        start = time.perf_counter()
        logits = (model.model(x)[0,-1] @ head[:4].T).astype(mx.float32)
        probs = mx.softmax(logits).tolist()
        ms = (time.perf_counter()-start)*1000
        assert abs(sum(probs)-1)<1e-5 and ms>0
        return probs,ms

    for (seed,arm),path in paths.items():
        dest = OUT/f"{seed}-{arm}.jsonl"
        restore(model,path)
        for _,ids in inputs[:4]:
            predict(ids)
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            with tmp.open("w") as f:
                for row,ids in inputs:
                    probs,ms = predict(ids)
                    print(json.dumps(dict(id=row["id"],probs=probs,ms=ms,tokens=len(ids))),file=f,flush=True)
            tmp.replace(dest)
        results = read(dest)
        assert [p["id"] for p in results]==[r["id"] for r in rows]
        assert results[0]["probs"]==predict(inputs[0][1])[0]
        note(f"Phase 13 {seed} {arm} verified {len(inputs)} timed predictions.")


if __name__=="__main__":
    with (OUT/"eval.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
