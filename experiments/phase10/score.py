"""Evaluate the frozen Phase 8 parents and children without updating weights."""
import fcntl
import json

from experiments.gate3.core import build_eval_arms
from experiments.phase8.preflight import ROOT, CONFIG, parent, alphabet, render
from experiments.phase8.run import mx, nn, load, linear_to_lora_layers, score, checksum, note
from experiments.phase8.report import ARMS,SEEDS
from experiments.phase10.check import checked
from experiments.phase10.design import HERE,OUT
from experiments.gate4.design import digest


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
    inputs = []
    seen = {}
    for r in rows:
        key = digest(r["questions"])
        if key in seen:
            assert seen[key]==r["expected"]
            continue
        seen[key] = r["expected"]
        a = build_eval_arms(r,labels,seed=2512)
        ids = tok.encode(render(tok,a["once_lastmap"]),add_special_tokens=False)
        assert len(ids)<=2048
        inputs.append((key,ids,4,a["target_idx_q"]))
    for (seed,arm),path in paths.items():
        d = OUT/str(seed)/arm
        d.mkdir(parents=True,exist_ok=True)
        score(model,head,inputs,d,path)
        note(f"Phase 10 {seed} {arm} verified {len(inputs)} unique predictions.")


if __name__=="__main__":
    with (OUT/"eval.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
