"""Serial, evaluation-only MLX comparison on a frozen panel."""
import fcntl
import json
import random
import time

from experiments.phase15.design import OUT,HERE,V1,WEIGHT,ARMS,SEEDS,checked,read,sha
from experiments.phase8.preflight import ROOT,CONFIG,parent,alphabet,render
from experiments.phase8.run import mx,nn,load,linear_to_lora_layers,restore,note
from kas_engine.prompts import build_payload,messages_for


def jobs():
    assert sha(V1/"model.safetensors")==WEIGHT
    yield "native",V1,False,[("v1",None)]
    yield "quantized",V1,True,[("v1_q4",None)]
    meta = json.loads((HERE.parent/"gate4_replication.json").read_text())["checkpoints"]
    q3 = []
    for s in SEEDS:
        p = ROOT/f"seed{s}"/"mixed_pq"/"adapters.safetensors"
        assert sha(p)==meta[f"q3-{s}"]["mixed_pq"]["sha256"]
        q3.append((f"q3_mixed-{s}",p))
    yield "q3",ROOT/"base",True,q3
    meta = json.loads((HERE.parent/"phase8/results.json").read_text())["hashes"]
    q35 = []
    for s in SEEDS:
        for a in ARMS[:-1]:
            p = parent(s) if a=="starting" else OUT.parent/"phase8"/str(s)/a/"adapters.safetensors"
            assert sha(p)==meta[f"{s}/{a}"]["adapter"]
            q35.append((f"{a}-{s}",p))
    yield "q35",ROOT/"base35",True,q35


def evaluate(kind,path,quantize,models,rows):
    model,tok = load(str(path),lazy=True)
    if quantize:
        nn.quantize(model,group_size=64,bits=4,class_predicate=lambda p,m:isinstance(m,nn.Linear))
    mx.eval(model.parameters())
    assert (model.language_model if kind=="q35" else model).args.tie_word_embeddings
    labels,codes = alphabet(tok)
    assert labels[:5]==list("ABCDE")
    head = model.model.embed_tokens.weight[mx.array(codes)]
    mx.eval(head)
    model.freeze()
    if kind in ("q3","q35"):
        config = dict(CONFIG,num_layers=32 if kind=="q35" else 36)
        linear_to_lora_layers(model,config["num_layers"],config["lora_parameters"])
    model.eval()
    inputs = []
    for r in rows:
        q = r["questions"]["q"]
        payload,keys = build_payload(r["state"],"choice",q["instructions"],q["criteria"],labels)
        assert keys==labels[:len(keys)]
        ids = tok.encode(render(tok,messages_for(payload,True)),add_special_tokens=False)
        assert len(ids)<=2048
        inputs.append((r["id"],ids,len(keys),keys.index(r["expected"]["q"])))
    random.Random(2512).shuffle(inputs)

    def predict(ids,n):
        x = mx.array([ids])
        mx.eval(x)
        start = time.perf_counter()
        logits = (model.model(x)[0,-1] @ head[:n].T).astype(mx.float32)
        probs = mx.softmax(logits).tolist()
        ms = (time.perf_counter()-start)*1000
        assert abs(sum(probs)-1)<1e-5 and ms>0
        return probs,ms

    for name,adapter in models:
        if adapter:
            assert json.loads((adapter.parent/"adapter_config.json").read_text())==config
            restore(model,adapter)
        dest = OUT/f"{name}.jsonl"
        for _,ids,n,_ in inputs[:5]:
            predict(ids,n)
        if not dest.exists():
            tmp = dest.with_suffix(".tmp")
            with tmp.open("w") as f:
                for rid,ids,n,gold in inputs:
                    probs,ms = predict(ids,n)
                    print(json.dumps(dict(id=rid,gold=gold,probs=probs,ms=ms,tokens=len(ids))),file=f,flush=True)
            tmp.replace(dest)
        results = read(dest)
        assert [r["id"] for r in results]==[v[0] for v in inputs]
        assert results[0]["probs"]==predict(*inputs[0][1:3])[0]
        note(f"Phase 15 {name} verified {len(results)} timed predictions.")


if __name__=="__main__":
    with (OUT/"eval.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = checked()
        mx.set_cache_limit(1<<30)
        for job in list(jobs()):
            evaluate(*job,rows)
            mx.clear_cache()
