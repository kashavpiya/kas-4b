"""Emit self-contained Colab paired pilot notebooks (`exact_qq` vs `mixed_pq`) for Qwen3 / Qwen3.5."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVISIONS = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
}


def build(model_id, max_tokens=1792, eval_limit=2048, train_pool=320, epochs=2,
          grad_accum=16, target_modules=None, rank=16, seed=2512):
    assert model_id in REVISIONS
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]
    manifest = json.loads((ROOT / "experiments/gate2_manifest_2026-12-23.json").read_text())
    exp_sha = {sp: manifest["splits"][sp]["sha256_prefix"] for sp in ("train", "dev", "cal")}

    cell1 = "\n\n".join([
        '''import hashlib, importlib.util, json, math, os, random, subprocess, sys, time
from collections import Counter
import torch
assert torch.cuda.is_available(), "Select free T4 GPU"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "peft>=0.18", "accelerate", "bitsandbytes>=0.48"])
import accelerate, bitsandbytes, peft, transformers
print("Versions:", dict(py=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                        tf=transformers.__version__, peft=peft.__version__, bnb=bitsandbytes.__version__,
                        has_fla=importlib.util.find_spec("fla") is not None,
                        has_causal_conv1d=importlib.util.find_spec("causal_conv1d") is not None))''',
        (ROOT / "kas_engine/prompts.py").read_text(),
        (ROOT / "experiments/gate2/generators.py").read_text(),
        (ROOT / "experiments/gate3/core.py").read_text().replace(
            "from kas_engine.prompts import REPEAT, SYSTEM, build_payload, messages_for\n", ""
        ),
    ])

    cell2 = f'''from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft import get_peft_model_state_dict, set_peft_model_state_dict

MODEL_ID = {model_id!r}
MODEL_REVISION = {REVISIONS[model_id]!r}
SEED = {int(seed)}
EPOCHS = {int(epochs)}
TRAIN_POOL = {int(train_pool)}
GRAD_ACCUM = {int(grad_accum)}
MAX_TOK = {int(max_tokens)}
EVAL_LIMIT = {int(eval_limit)}
LORA_R = {int(rank)}
TARGET_MODULES = {list(target_modules)!r}
LR = 1e-4
EXP_SHA_PY312 = {exp_sha!r}

def _sha(rows):
    return hashlib.sha256("".join(json.dumps(r, ensure_ascii=False) + "\\n" for r in rows).encode()).hexdigest()[:16]

all_train, _ = generate_split("train", 2000, seed=SEED)
all_dev, _ = generate_split("dev", 400, seed=SEED)
all_cal, _ = generate_split("cal", 200, seed=SEED)
# Cross-version safe invariants (CPython 3.12 vs 3.13 RNG sequences differ).
assert {{r["group_id"] for r in all_train}}.isdisjoint({{r["group_id"] for r in all_dev}})
assert {{prompt_fingerprint(r) for r in all_train}}.isdisjoint({{prompt_fingerprint(r) for r in all_dev}})
assert {{r["group_id"] for r in all_train}}.isdisjoint({{r["group_id"] for r in all_cal}})
assert all_dev == generate_split("dev", 400, seed=SEED)[0]
RUN_SHAS = dict(py=sys.version.split()[0], train=_sha(all_train), dev=_sha(all_dev), cal=_sha(all_cal))
print("RUN_SHAS:", RUN_SHAS)

dev_by_skill = {{}}
for r in all_dev:
    dev_by_skill.setdefault(r["skill"], []).append(r)
dev_slice = []
for sk, rs in sorted(dev_by_skill.items()):
    cap = 49 if sk == "retrieval_catalog" else 25
    dev_slice.extend(rs[:cap])
cal_slice = all_cal[:100]
print("train_pool:", TRAIN_POOL, "max_tok:", MAX_TOK, "dev_slice:", len(dev_slice), "cal_slice:", len(cal_slice))

torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); random.seed(SEED)
t_load = time.monotonic()
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
labels, codes = alphabet(tok)
qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                          bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, device_map={{"": 0}},
                                            dtype=torch.float16, quantization_config=qcfg)
base.config.use_cache = False
model = get_peft_model(prepare_model_for_kbit_training(base),
                       LoraConfig(r=LORA_R, lora_alpha=LORA_R*2, lora_dropout=0.0,
                                  target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
INIT = {{k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}}
LAYER_TYPES = dict(Counter(getattr(base.config, "layer_types", []))) or {{"full_attention": "all"}}
TRAINABLE = sum(p.numel() for p in model.parameters() if p.requires_grad)
LOAD_S = round(time.monotonic() - t_load, 2)
print("Loaded", type(base).__name__, "load_s=", LOAD_S, "trainable=", TRAINABLE, "layers=", LAYER_TYPES)

def reset_adapter():
    set_peft_model_state_dict(model, {{k: v.clone() for k, v in INIT.items()}})

def sc(x, n_opts):
    return model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1, codes[:n_opts]].float()

def eval_dev(tag):
    model.eval()
    recs = []
    per_item = []
    skipped = Counter()
    t0 = time.monotonic()
    with torch.no_grad():
        for row in dev_slice:
            arms = build_eval_arms(row, labels, seed=SEED)
            rec = {{"id": row["id"], "skill": row["skill"], "n_opts": arms["n_opts"], "target_idx_q": arms["target_idx_q"]}}
            compact = {{"id": row["id"], "sk": row["skill"], "n": arms["n_opts"]}}
            if arms["eligible_rotate"]:
                rec["lp_idx"] = arms["lp_idx"]
            arm_names = ("once_raw", "exact_lastmap") + (("rotated_lastmap", "keep_letters_lastmap") if arms["eligible_rotate"] else ())
            for an in arm_names:
                ids = tok.encode(render(tok, arms[an]), add_special_tokens=False)
                if len(ids) > EVAL_LIMIT:
                    skipped[an] += 1
                    continue
                x = torch.tensor([ids], device="cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = sc(x, arms["n_opts"])[0].cpu().tolist()
                probs = softmax(lg, 1.0)
                ok = (probs.index(max(probs)) == arms["target_idx_q"])
                rec[an] = {{"tokens": len(ids), "probs": probs, "correct": ok}}
                short = {{"once_raw": "o", "exact_lastmap": "e", "rotated_lastmap": "r", "keep_letters_lastmap": "k"}}[an]
                compact[short] = int(ok)
                if an == "rotated_lastmap":
                    compact["pq_r"] = round(probs[arms["target_idx_q"]], 4)
                    compact["pp_r"] = round(probs[arms["lp_idx"]], 4)
            recs.append(rec)
            per_item.append(compact)
    # Fit scalar temperature on cal_slice once_raw (n_opts <= 10).
    cal_lg = []
    with torch.no_grad():
        for row in cal_slice:
            arms = build_eval_arms(row, labels, seed=SEED)
            if arms["n_opts"] > 10:
                continue
            ids = tok.encode(render(tok, arms["once_raw"]), add_special_tokens=False)
            if len(ids) > EVAL_LIMIT:
                continue
            x = torch.tensor([ids], device="cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                lg = sc(x, arms["n_opts"])[0].cpu().tolist()
            cal_lg.append((lg, arms["target_idx_q"]))
    tfit = fit_temperature(cal_lg) if cal_lg else None
    s = summarize_predictions(recs)
    m = [r for r in recs if all(k in r for k in ("once_raw", "exact_lastmap", "rotated_lastmap", "keep_letters_lastmap"))]
    s["matched_n"] = len(m)
    s["matched_acc"] = {{k: round(sum(r[k]["correct"] for r in m)/len(m), 4) for k in ("once_raw", "exact_lastmap", "rotated_lastmap", "keep_letters_lastmap")}} if m else {{}}
    s["cal_temp"] = tfit
    s["eval_seconds"] = round(time.monotonic()-t0, 2)
    s["skipped"] = dict(skipped)
    s["per_item"] = per_item
    print(f"EVAL [{{tag}}] ({{s['eval_seconds']}}s) matched={{len(m)}} acc={{s['matched_acc']}} cal_T={{tfit}}")
    for k, v in s["arms"].items():
        print(f"  {{k:22s}}: {{v['correct']:3d}}/{{v['n']}} ({{100*v['acc']:5.1f}}%) nll={{v['nll']:.4f}} P(Lq)={{v['mean_p_Lq']}} P(Lp)={{v['mean_p_Lp']}} #Lp={{v['argmax_Lp']}} ret<=68={{v['retrieval_le68']}} ret>=69={{v['retrieval_ge69']}}")
    return s

def train_arm(mode):
    reset_adapter()
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); random.seed(SEED)
    rng = random.Random(f"{{SEED}}:arm:{{mode}}")
    fit_rows = []
    for r in all_train[:TRAIN_POOL]:
        m_eq, _, _, _, _ = build_train_messages(r, labels, random.Random(0), "exact_qq")
        if len(tok.encode(render(tok, m_eq), add_special_tokens=False)) <= MAX_TOK:
            fit_rows.append(r)
    ret_68 = sum(1 for r in fit_rows if r["skill"] == "retrieval_catalog" and r["option_count"] <= 68)
    ret_69 = sum(1 for r in fit_rows if r["skill"] == "retrieval_catalog" and r["option_count"] >= 69)
    schedule = []
    for ep in range(EPOCHS):
        ep_rows = list(fit_rows)
        random.Random(f"{{SEED}}:ep:{{ep}}").shuffle(ep_rows)
        schedule.extend(ep_rows)
    total_steps = len(schedule) // GRAD_ACCUM
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.1, 1.0 - 0.9 * (s / max(1, total_steps))))
    scaler = torch.amp.GradScaler("cuda", init_scale=2**10)
    model.train()
    t0 = time.monotonic()
    tokens, pq_count, ovf = 0, 0, 0
    losses = []
    for step in range(total_steps):
        opt.zero_grad(set_to_none=True)
        sl = 0.0
        for j in range(GRAD_ACCUM):
            r = schedule[step * GRAD_ACCUM + j]
            msgs, target_idx, n_opts, used_pq, pq = build_train_messages(r, labels, rng, mode)
            ids = tok.encode(render(tok, msgs), add_special_tokens=False)
            if len(ids) > MAX_TOK:
                ids = tok.encode(render(tok, messages_for(pq, False)), add_special_tokens=False)
                used_pq = False
            pq_count += int(used_pq)
            x = torch.tensor([ids], device="cuda")
            y = torch.tensor([target_idx], device="cuda")
            tokens += x.numel()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(sc(x, n_opts), y)
            assert torch.isfinite(loss)
            sl += loss.item() / GRAD_ACCUM
            scaler.scale(loss / GRAD_ACCUM).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
        ps_ = scaler.get_scale()
        scaler.step(opt); scaler.update()
        if scaler.get_scale() < ps_:
            ovf += 1
        else:
            sched.step()
        losses.append(round(sl, 4))
        if (step + 1) % 10 == 0 or step == 0 or step + 1 == total_steps:
            dt = time.monotonic() - t0
            print(f"  [{{mode}}] step {{step+1}}/{{total_steps}} loss={{sl:.4f}} gn={{norm.item():.3f}} tok/s={{tokens/dt:.1f}} pq={{pq_count}} ovf={{ovf}}", flush=True)
    torch.cuda.synchronize()
    el = time.monotonic() - t0
    if mode == "mixed_pq":
        torch.save(get_peft_model_state_dict(model), "/content/mixed_pq_adapter.pt")
    return dict(
        mode=mode, fit_rows=len(fit_rows), train_ret_le68=ret_68, train_ret_ge69=ret_69,
        epochs=EPOCHS, steps=total_steps, tokens=tokens, pq_exposures=pq_count,
        overflow_steps=ovf, seconds=round(el, 2), tok_per_s=round(tokens/el, 2),
        peak_alloc_GiB=round(torch.cuda.max_memory_allocated()/2**30, 3),
        first_loss=losses[0], last_loss=losses[-1], losses=losses,
    )

OUT = {{"model_id": MODEL_ID, "revision": MODEL_REVISION, "model_class": type(base).__name__,
        "trainable_params": TRAINABLE, "layer_types": LAYER_TYPES, "target_modules": TARGET_MODULES,
        "lora_r": LORA_R, "max_tokens": MAX_TOK, "eval_limit": EVAL_LIMIT,
        "train_pool": TRAIN_POOL, "epochs": EPOCHS, "load_seconds": LOAD_S, "run_shas": RUN_SHAS,
        "base_eval": eval_dev("base")}}
open("/content/pilot_state.json", "w").write(json.dumps(OUT))
for mode in ("exact_qq", "mixed_pq"):
    tr = train_arm(mode)
    ev = eval_dev(mode)
    OUT[mode] = {{"train": tr, "eval": ev}}
    open("/content/pilot_state.json", "w").write(json.dumps(OUT))
print("=== PAIRED_PILOT_SUMMARY_JSON ===")
print(json.dumps(OUT))
'''

    compile(cell1, "cell1", "exec")
    compile(cell2, "cell2", "exec")
    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": [
            {"cell_type": "code", "metadata": {}, "source": cell1.splitlines(True), "execution_count": None, "outputs": []},
            {"cell_type": "code", "metadata": {}, "source": cell2.splitlines(True), "execution_count": None, "outputs": []},
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-4B", choices=sorted(REVISIONS))
    parser.add_argument("--max-tokens", type=int, default=1792)
    parser.add_argument("--eval-limit", type=int, default=2048)
    parser.add_argument("--train-pool", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--target-modules", nargs="+", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    nb = build(
        args.model, max_tokens=args.max_tokens, eval_limit=args.eval_limit,
        train_pool=args.train_pool, epochs=args.epochs, rank=args.rank,
        target_modules=args.target_modules,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(nb, indent=1))
    print("Wrote", args.out, "bytes:", args.out.stat().st_size)
