"""Serial, evaluation-only MLX runner with atomic adapter completion."""
import fcntl
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

from experiments.gate3.core import build_eval_arms
from experiments.gate4.design import read, digest, MODES, ROOT
from experiments.gate4.replication import folder, SEEDS
from experiments.gate4.run import CONFIG, checksum
from experiments.phase3.prepare import OUT
from kas_engine.prompts import alphabet, render

ARMS = ("once_raw","exact_lastmap","rotated_lastmap")


def evaluate(name, rows, report, *, arms=ARMS, out=OUT):
    hybrid = name == "q35"
    model, tok = load(str(ROOT/("base35" if hybrid else "base")), lazy=True)
    nn.quantize(model, group_size=64, bits=4, class_predicate=lambda p,m:isinstance(m,nn.Linear))
    mx.eval(model.parameters())
    labels, codes = alphabet(tok)
    head = model.model.embed_tokens.weight[mx.array(codes)]
    model.freeze()
    config = dict(CONFIG, num_layers=32 if hybrid else 36)
    linear_to_lora_layers(model,config["num_layers"],config["lora_parameters"])
    model.eval()
    encoded = []
    for row in rows:
        a = build_eval_arms(row,labels,seed=2512)
        inputs = [tok.encode(render(tok,a[k]),add_special_tokens=False) for k in arms]
        assert max(map(len,inputs)) <= 2048
        encoded.append((row,a,inputs))

    def predict(ids,n):
        x = mx.array([ids])
        mx.eval(x)
        start = time.perf_counter()
        logits = (model.model(x)[0,-1] @ head[:n].T).astype(mx.float32)
        probs = mx.softmax(logits).tolist()
        ms = (time.perf_counter()-start)*1000
        assert abs(sum(probs)-1)<1e-5
        return probs, ms

    for seed in SEEDS:
        for mode in MODES:
            key = f"{name}-{seed}"
            dest = out/f"{key}-{mode}.jsonl"
            d = folder(name,seed)/mode
            path = d/"adapters.safetensors"
            assert checksum(path)==report["checkpoints"][key][mode]["sha256"]
            assert json.loads((d/"adapter_config.json").read_text())==config
            if dest.exists():
                assert [r["id"] for r in read(dest)]==[r["id"] for r in rows]
                continue
            weights = mx.load(str(path))
            assert weights.keys()==dict(tree_flatten(model.trainable_parameters())).keys()
            model.load_weights(list(weights.items()),strict=False)
            for ids in encoded[0][2]:
                predict(ids,4)
            tmp = dest.with_suffix(".tmp")
            with tmp.open("w") as f:
                for i,(row,a,inputs) in enumerate(encoded):
                    record = dict(id=row["id"],domain=row["domain"],gold=a["target_idx_q"],old=a["lp_idx"])
                    for j in range(len(arms)):
                        k = (i+j)%len(arms)
                        p,ms = predict(inputs[k],a["n_opts"])
                        record[arms[k]] = dict(probs=p,ms=ms,pred=p.index(max(p)))
                    print(json.dumps(record),file=f,flush=True)
            tmp.replace(dest)
            print(time.strftime("%H:%M:%S"),dest,flush=True)
            with open("PROGRESS.md","a") as f:
                print("-",time.strftime("%H:%M UTC",time.gmtime()),out.name,key,mode,f"completed {len(rows)} development items across {len(arms)} formats.",file=f)


def main():
    with (OUT/"eval.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = read(OUT/"rows.jsonl")
        assert digest(rows)==json.loads(Path("experiments/phase3/manifest.json").read_text())["rows_sha256"]
        report = json.loads(Path("experiments/gate4_replication.json").read_text())
        mx.set_cache_limit(1<<30)
        for name in ("q3","q35"):
            evaluate(name,rows,report)
            mx.clear_cache()


if __name__=="__main__":
    main()
