"""Local paired LoRA transfer experiment. Save trained weights before scoring."""
import hashlib
import json
import math
import time
from importlib.metadata import version
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.tuner.trainer import grad_checkpoint

from experiments.gate4.design import prepare, ROOT, SEED, MODES, digest
from experiments.gate4.download import BASE, REV
from experiments.gate3.core import build_eval_arms
from kas_engine.prompts import alphabet, render

CONFIG = dict(num_layers=36, fine_tune_type="lora", lora_parameters=dict(
    rank=16, scale=2.0, dropout=0.0, keys=["self_attn.q_proj","self_attn.v_proj"]))
OUT = ROOT / f"seed{SEED}"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint(folder, model, stats, opt=None):
    temp = folder/"next.safetensors"
    weights = dict(tree_flatten(model.trainable_parameters()))
    if opt is not None:
        weights.update({"opt."+k:v for k,v in tree_flatten(opt.state)})
        mx.save_safetensors(str(temp), weights, metadata={"stats":json.dumps(stats)})
        temp.replace(folder/"resume.safetensors")
    else:
        mx.save_safetensors(str(temp), weights)
        temp.replace(folder/"adapters.safetensors")
        (folder/"adapter_config.json").write_text(json.dumps(CONFIG, indent=2))
        (folder/"train.json").write_text(json.dumps(stats, indent=2))


def fit(mode, model, head, samples, init):
    folder = OUT / mode
    folder.mkdir(exist_ok=True)
    file = folder/"adapters.safetensors"
    if file.exists() and (folder/"train.json").exists():
        return
    model.load_weights(list(init.items()), strict=False)
    model.train()
    opt = optim.AdamW(learning_rate=1e-4, bias_correction=True)
    stats = []
    resume = folder/"resume.safetensors"
    if resume.exists():
        weights, meta = mx.load(str(resume), return_metadata=True)
        model.load_weights([(k,v) for k,v in weights.items() if not k.startswith("opt.")], strict=False)
        opt.state = tree_unflatten([(k[4:],v) for k,v in weights.items() if k.startswith("opt.")])
        stats = json.loads(meta["stats"])
    def loss_fn(net, x, y, n):
        logits = net.model(x)[:, -1, :] @ head[:n].T
        return nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="mean")
    grad_fn = nn.value_and_grad(model, loss_fn)
    steps = len(samples)//16
    for step in range(len(stats), steps):
        t = time.monotonic()
        grad = None
        loss = 0
        tokens = 0
        for ids,y,n,_ in samples[step*16:step*16+16]:
            val, g = grad_fn(model, mx.array([ids]), mx.array([y]), n)
            grad = g if grad is None else tree_map(lambda a,b:a+b, grad,g)
            mx.eval(grad, val)
            loss += val.item()/16
            tokens += len(ids)
        grad,norm = optim.clip_grad_norm(tree_map(lambda z:z/16,grad),1.0)
        if not math.isfinite(norm.item()+loss):
            raise ValueError("nonfinite loss/grad")
        opt.learning_rate = 1e-4*(1-0.9*step/steps)
        opt.update(model,grad)
        mx.eval(model.trainable_parameters(),opt.state)
        stat = dict(step=step+1, loss=loss, norm=norm.item(), tokens=tokens,
                    sec=round(time.monotonic()-t,2), peak_gb=round(mx.get_peak_memory()/1e9,2))
        stats.append(stat)
        print(mode,stat,flush=True)
        if step % 4 == 0:
            checkpoint(folder,model,stats,opt)
    checkpoint(folder, model,stats)
    print("saved",file,checksum(file),flush=True)


def score(mode, model, head, tok, labels, groups):
    folder = OUT/mode
    file = folder/"adapters.safetensors"
    weights = mx.load(str(file))
    assert weights.keys() == dict(tree_flatten(model.trainable_parameters())).keys()
    model.load_weights(list(weights.items()), strict=False)
    model.eval()
    for group,rows in groups.items():
        path = folder/(group+".jsonl")
        if path.exists():
            continue
        with path.with_suffix(".tmp").open("w") as out:
            for i,row in enumerate(rows):
                arms = build_eval_arms(row,labels,seed=SEED)
                n = arms["n_opts"]
                gold = arms["target_idx_q"]
                old = arms["lp_idx"]
                rec = dict(id=row["id"], n=n, gold=gold, old=old)
                for key,arm in zip("oerk",["once_raw","exact_lastmap","rotated_lastmap","keep_letters_lastmap"]):
                    ids = tok.encode(render(tok,arms[arm]),add_special_tokens=False)
                    if len(ids)>2048:
                        raise ValueError("evaluation overflow")
                    logits = (model.model(mx.array([ids]))[0,-1] @ head[:n].T).astype(mx.float32)
                    probs = mx.softmax(logits).tolist()
                    pred = probs.index(max(probs))
                    rec[key] = int(pred == gold)
                    rec["p_"+key] = probs[gold]
                    rec["nll_"+key] = -math.log(max(probs[gold],1e-30))
                    if key=="r":
                        rec.update(stale=int(pred==old),pp_r=probs[old])
                print(json.dumps(rec),file=out,flush=True)
                if (i+1)%50==0:
                    print(mode,group,i+1,flush=True)
        path.with_suffix(".tmp").replace(path)
        print("scored",mode,group,len(rows),flush=True)


def main():
    import argparse
    global OUT, CONFIG
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--q35", action="store_true")
    args = parser.parse_args()
    base, revision = BASE, REV
    OUT = ROOT / f"seed{args.seed}"
    if args.q35:
        from experiments.gate3.make_paired_pilot import REVISIONS
        from experiments.gate4.hybrid import enable_training
        enable_training()
        base = ROOT / "base35"
        revision = REVISIONS["Qwen/Qwen3.5-4B"]
        OUT = ROOT / f"q35_seed{args.seed}"
        CONFIG = dict(CONFIG, num_layers=32)
    OUT.mkdir(exist_ok=True, parents=True)
    mx.set_cache_limit(1<<30)
    model,tok = load(str(base), lazy=True)
    nn.quantize(model,group_size=64,bits=4,class_predicate=lambda p,m:isinstance(m,nn.Linear))
    mx.eval(model.parameters())
    labels,codes = alphabet(tok)
    head = model.model.embed_tokens.weight[mx.array(codes)]
    assert (model.language_model if args.q35 else model).args.tie_word_embeddings
    model.freeze()
    mx.random.seed(args.seed)
    linear_to_lora_layers(model,CONFIG["num_layers"],CONFIG["lora_parameters"])
    init = dict(tree_flatten(model.trainable_parameters()))
    mx.eval(init,head)
    assert sum(v.size for v in init.values())==(1835008 if args.q35 else 5898240)
    groups,arms,manifest = prepare(tok,labels,args.seed)
    manifest.update(revision=revision, config=CONFIG, quantization="MLX affine 4bit linear only group 64",
                    packages={p:version(p) for p in ("mlx","mlx-lm","transformers")},
                    arms={m:digest(v) for m,v in arms.items()})
    mp = OUT/"manifest.json"
    if mp.exists() and json.loads(mp.read_text())!=manifest:
        raise ValueError("Changed experiment. Use a new output folder")
    mp.write_text(json.dumps(manifest,indent=2))
    print("ready",manifest["tokens"],flush=True)
    grad_checkpoint(model.layers[0])
    for mode in MODES:
        fit(mode,model,head,arms[mode],init)
    for mode in MODES:
        score(mode,model,head,tok,labels,groups)


if __name__ == "__main__":
    main()
