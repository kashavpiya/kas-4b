"""Generate self-contained, checkpoint-resumable Gate 3 pilot Colab notebooks.

Embeds `kas_engine/prompts.py`, `experiments/gate2/generators.py`, and `experiments/gate3/core.py`
directly so zero file uploads are required. NEVER generates or loads `locked_eval`.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVISIONS = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
}


def build_pilot_notebook(model_id, regime="standard", rank=16, max_steps=125,
                         grad_accum=16, max_tokens=1024, max_train_seconds=2400,
                         eval_limit=2048, seed=2512, target_modules=None):
    assert model_id in REVISIONS
    assert regime in ("standard", "shuffled")
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    # Record expected sha256 prefixes from local manifest (if present) for integrity verification.
    expected_sha = {}
    manifest_path = ROOT / "experiments/gate2_manifest_2026-12-23.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        for sp in ("train", "dev", "cal"):
            expected_sha[sp] = m["splits"][sp]["sha256_prefix"]

    cells = []

    def code(src):
        compile(src, "<gate3_pilot>", "exec")
        cells.append({
            "cell_type": "code",
            "metadata": {},
            "source": src.splitlines(True),
            "execution_count": None,
            "outputs": [],
        })

    code(
        '''import hashlib, importlib.util, json, math, os, platform, random, subprocess, sys, time, traceback
from collections import Counter
import torch

assert torch.cuda.is_available(), "Select a free T4 GPU first"
print("GPU:", torch.cuda.get_device_name(0),
      "VRAM_GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 3))
print("Python:", platform.python_version(), "torch:", torch.__version__, "cuda:", torch.version.cuda)

subprocess.check_call([
    sys.executable, "-m", "pip", "install", "-q",
    "transformers==5.27.1", "peft>=0.18", "accelerate", "bitsandbytes>=0.48"
])

import accelerate, bitsandbytes, peft, transformers
print("Versions:", dict(
    transformers=transformers.__version__,
    peft=peft.__version__,
    accelerate=accelerate.__version__,
    bitsandbytes=bitsandbytes.__version__,
    has_fla=importlib.util.find_spec("fla") is not None,
    has_causal_conv1d=importlib.util.find_spec("causal_conv1d") is not None,
))
'''
    )

    code((ROOT / "kas_engine/prompts.py").read_text())
    code((ROOT / "experiments/gate2/generators.py").read_text())
    code(
        (ROOT / "experiments/gate3/core.py")
        .read_text()
        .replace("from kas_engine.prompts import REPEAT, SYSTEM, build_payload, messages_for\n", "")
    )

    code(
        f'''# Configuration & deterministic Gate 2 data generation (locked_eval is NEVER generated/opened).
CONFIG = {{
    "model_id": {model_id!r},
    "revision": {REVISIONS[model_id]!r},
    "regime": {regime!r},
    "lora_r": {int(rank)},
    "lora_alpha": {int(rank) * 2},
    "target_modules": {list(target_modules)!r},
    "grad_accum": {int(grad_accum)},
    "max_steps": {int(max_steps)},
    "max_tokens": {int(max_tokens)},
    "eval_limit": {int(eval_limit)},
    "max_train_seconds": {int(max_train_seconds)},
    "lr": 1e-4,
    "seed": {int(seed)},
    "ckpt_every_steps": 25,
    "ckpt_path": "/content/gate3_ckpt.pt",
    "expected_sha": {expected_sha!r},
}}
print("CONFIG:", json.dumps(CONFIG, indent=2))

def _sha_rows(rows):
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\\n" for r in rows)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

train_rows, train_counts = generate_split("train", 2000, seed=CONFIG["seed"])
dev_rows, dev_counts = generate_split("dev", 400, seed=CONFIG["seed"])
cal_rows, cal_counts = generate_split("cal", 200, seed=CONFIG["seed"])
for sp, rs in (("train", train_rows), ("dev", dev_rows), ("cal", cal_rows)):
    sha = _sha_rows(rs)
    exp = CONFIG["expected_sha"].get(sp)
    print(f"Generated {{sp}}: {{len(rs)}} rows, py={{platform.python_version()}}, sha256={{sha}} (py312_ref={{exp}})")
assert {{r["group_id"] for r in train_rows}}.isdisjoint({{r["group_id"] for r in dev_rows}})
assert {{r["group_id"] for r in train_rows}}.isdisjoint({{r["group_id"] for r in cal_rows}})
assert {{r["group_id"] for r in dev_rows}}.isdisjoint({{r["group_id"] for r in cal_rows}})
assert {{prompt_fingerprint(r) for r in train_rows}}.isdisjoint({{prompt_fingerprint(r) for r in dev_rows}})
'''
    )

    code(
        '''from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft import get_peft_model_state_dict, set_peft_model_state_dict

torch.manual_seed(CONFIG["seed"])
torch.cuda.manual_seed_all(CONFIG["seed"])
random.seed(CONFIG["seed"])

t_load = time.monotonic()
tok = AutoTokenizer.from_pretrained(CONFIG["model_id"], revision=CONFIG["revision"])
labels, codes = alphabet(tok)
quant = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
)
base = AutoModelForCausalLM.from_pretrained(
    CONFIG["model_id"], revision=CONFIG["revision"],
    device_map={"": 0}, dtype=torch.float16, quantization_config=quant,
)
base.config.use_cache = False
model = get_peft_model(
    prepare_model_for_kbit_training(base),
    LoraConfig(
        r=CONFIG["lora_r"], lora_alpha=CONFIG["lora_alpha"], lora_dropout=0.0,
        target_modules=CONFIG["target_modules"], task_type="CAUSAL_LM",
    ),
)
model.print_trainable_parameters()
load_seconds = round(time.monotonic() - t_load, 2)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
layer_types = dict(Counter(getattr(base.config, "layer_types", []))) or {"full_attention": "all"}
print("Loaded:", type(base).__name__, "use_cache:", base.config.use_cache,
      "load_s:", load_seconds, "trainable:", trainable_params, "layers:", layer_types)

def score_logits(x, n_opts):
    out = model(input_ids=x, use_cache=False, logits_to_keep=1)
    return out.logits[:, -1, codes[:n_opts]].float()

def encode_train_example(row, rng):
    q_name = next(iter(row["questions"]))
    q = row["questions"][q_name]
    crit, keys, target_idx, _ = permute_row_for_exposure(
        row, rng, shuffle_choices=(CONFIG["regime"] == "shuffled")
    )
    payload, mapped = build_payload(row.get("state"), q["type"], q["instructions"], crit, labels)
    assert mapped == keys
    try:
        ids, repeated = encode_prompt(tok, payload, CONFIG["max_tokens"], repeat=True)
    except ValueError:
        return None
    return torch.tensor([ids], device="cuda"), torch.tensor([target_idx], device="cuda"), len(keys), repeated

def save_ckpt(path, optimizer, scaler, scheduler, cursor, step, tokens_seen, history):
    tmp = path + ".tmp"
    torch.save({
        "config": CONFIG,
        "adapter": {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()},
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "scheduler": scheduler.state_dict(),
        "py_rng": random.getstate(),
        "torch_rng": torch.get_rng_state().cpu().clone(),
        "cuda_rng": [s.cpu().clone() for s in torch.cuda.get_rng_state_all()],
        "cursor": cursor, "step": step, "tokens_seen": tokens_seen, "history": list(history),
    }, tmp)
    os.replace(tmp, path)
'''
    )

    code(
        '''# Train with atomic checkpoint resume + hard wall-clock budget guard.
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=CONFIG["lr"])
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda s: max(0.1, 1.0 - 0.9 * (s / max(1, CONFIG["max_steps"])))
)
scaler = torch.amp.GradScaler("cuda", init_scale=2**10)

shuffle_rng = random.Random(f'{CONFIG["seed"]}:train:{CONFIG["regime"]}')
start_step = 0
cursor = 0
tokens_seen = 0
skipped_over_limit = 0
once_fallbacks = 0
history = []

if os.path.exists(CONFIG["ckpt_path"]):
    ckpt = torch.load(CONFIG["ckpt_path"], weights_only=False)
    assert ckpt["config"]["model_id"] == CONFIG["model_id"] and ckpt["config"]["regime"] == CONFIG["regime"]
    set_peft_model_state_dict(model, ckpt["adapter"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    scheduler.load_state_dict(ckpt["scheduler"])
    random.setstate(ckpt["py_rng"])
    torch.set_rng_state(ckpt["torch_rng"].cpu().to(torch.uint8))
    torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in ckpt["cuda_rng"]])
    start_step = ckpt["step"]
    cursor = ckpt["cursor"]
    tokens_seen = ckpt["tokens_seen"]
    history = ckpt["history"]
    print(f"RESUMED from step {start_step}, cursor {cursor}, tokens {tokens_seen}")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
t_train = time.monotonic()
model.train()
stopped_early = False

for step in range(start_step, CONFIG["max_steps"]):
    if step > start_step and (time.monotonic() - t_train) >= CONFIG["max_train_seconds"]:
        stopped_early = True
        break
    t_step = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    used = 0
    step_tok = 0
    step_loss = 0.0
    micro_losses = []
    # Collect valid examples up to grad_accum.
    batch_items = []
    while len(batch_items) < CONFIG["grad_accum"] and cursor < len(train_rows):
        row = train_rows[cursor]
        cursor += 1
        enc = encode_train_example(row, shuffle_rng)
        if enc is None:
            skipped_over_limit += 1
            continue
        batch_items.append(enc)
    if not batch_items:
        break
    for x, target, n_opts, repeated in batch_items:
        once_fallbacks += int(not repeated)
        step_tok += x.numel()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(score_logits(x, n_opts), target)
        assert torch.isfinite(loss), f"Non-finite loss at step {step}"
        step_loss += loss.item() / len(batch_items)
        scaler.scale(loss / len(batch_items)).backward()
        used += 1
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=False)
    prev_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() >= prev_scale:
        scheduler.step()
    torch.cuda.synchronize()
    tokens_seen += step_tok
    dt = time.monotonic() - t_step
    entry = dict(step=step, cursor=cursor, n_ex=used, tokens=step_tok,
                 loss=round(step_loss, 4), grad_norm=round(norm.item(), 4),
                 lr=round(optimizer.param_groups[0]["lr"], 7),
                 seconds=round(dt, 2), tok_per_s=round(step_tok / dt, 2))
    history.append(entry)
    if (step + 1) % 10 == 0 or step == start_step:
        print(entry, flush=True)
    if (step + 1) % CONFIG["ckpt_every_steps"] == 0:
        save_ckpt(CONFIG["ckpt_path"], optimizer, scaler, scheduler, cursor, step + 1, tokens_seen, history)

save_ckpt(CONFIG["ckpt_path"], optimizer, scaler, scheduler, cursor, len(history), tokens_seen, history)
train_elapsed = time.monotonic() - t_train
peak_alloc = round(torch.cuda.max_memory_allocated() / 2**30, 3)
peak_res = round(torch.cuda.max_memory_reserved() / 2**30, 3)
print(f"TRAIN DONE: steps={len(history)} cursor={cursor}/{len(train_rows)} tokens={tokens_seen} "
      f"elapsed={train_elapsed:.1f}s tok/s={tokens_seen/max(1e-6, train_elapsed):.2f} "
      f"peak={peak_alloc}/{peak_res} GiB stopped_early={stopped_early}")
'''
    )

    code(
        '''# Evaluate on dev (Gate 1 arms) + fit temperature on cal (locked_eval stays SEALED!).
model.eval()

def run_eval(rows, eval_arms_list):
    records = []
    skipped = Counter()
    with torch.no_grad():
        for row in rows:
            arms = build_eval_arms(row, labels, seed=CONFIG["seed"])
            rec = {
                "id": row["id"], "group_id": row["group_id"], "skill": row["skill"],
                "n_opts": arms["n_opts"], "target_idx_q": arms["target_idx_q"],
            }
            if arms["eligible_rotate"]:
                rec["lp_idx"] = arms["lp_idx"]
            for arm_name in eval_arms_list:
                if arm_name in ("rotated_lastmap", "keep_letters_lastmap") and not arms["eligible_rotate"]:
                    continue
                ids = tok.encode(render(tok, arms[arm_name]), add_special_tokens=False)
                if len(ids) > CONFIG["eval_limit"]:
                    skipped[arm_name] += 1
                    continue
                x = torch.tensor([ids], device="cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    lg = score_logits(x, arms["n_opts"])[0].cpu().tolist()
                probs = softmax(lg, 1.0)
                pred = probs.index(max(probs))
                rec[arm_name] = {
                    "tokens": len(ids),
                    "probs": [round(p, 6) for p in probs],
                    "logits": [round(v, 5) for v in lg] if arms["n_opts"] <= 10 else None,
                    "correct": (pred == arms["target_idx_q"]),
                }
            records.append(rec)
    return records, dict(skipped)

t_eval = time.monotonic()
cal_records, cal_skip = run_eval(cal_rows, ("once_raw",))
cal_for_temp = [(r["once_raw"]["logits"], r["target_idx_q"]) for r in cal_records
                if "once_raw" in r and r["once_raw"]["logits"] is not None]
temp_fit = fit_temperature(cal_for_temp) if cal_for_temp else None

dev_records, dev_skip = run_eval(dev_rows, ("once_raw", "exact_lastmap", "rotated_lastmap", "keep_letters_lastmap"))
dev_summary = summarize_predictions(dev_records)
# Save adapter weights only (~few MB) for inspection if desired.
adapter_out = "/content/gate3_final_adapter.pt"
torch.save(get_peft_model_state_dict(model), adapter_out)

summary = {
    "config": CONFIG,
    "model_class": type(base).__name__,
    "trainable_params": trainable_params,
    "layer_types": layer_types,
    "load_seconds": load_seconds,
    "train": {
        "steps_completed": len(history),
        "cursor": cursor,
        "train_total": len(train_rows),
        "tokens_seen": tokens_seen,
        "skipped_over_limit": skipped_over_limit,
        "once_fallbacks": once_fallbacks,
        "elapsed_seconds": round(train_elapsed, 2),
        "tokens_per_second": round(tokens_seen / max(1e-6, train_elapsed), 2),
        "peak_alloc_GiB": peak_alloc,
        "peak_reserved_GiB": peak_res,
        "stopped_early": stopped_early,
        "first_loss": history[0]["loss"] if history else None,
        "last_loss": history[-1]["loss"] if history else None,
    },
    "cal_temperature_fit": temp_fit,
    "cal_skipped": cal_skip,
    "dev_skipped": dev_skip,
    "dev_summary": dev_summary,
    "eval_seconds": round(time.monotonic() - t_eval, 2),
    "caveat": "Gate 2 synthetic screening pilot only; locked_eval remains sealed. Not a leaderboard or paper claim.",
}
print("=== FULL_PILOT_SUMMARY_JSON ===")
print(json.dumps(summary, indent=2))
'''
    )
    return {
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(REVISIONS))
    parser.add_argument("--regime", default="standard", choices=("standard", "shuffled"))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=125)
    parser.add_argument("--max-train-seconds", type=int, default=2400)
    parser.add_argument("--target-modules", nargs="+", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    doc = build_pilot_notebook(
        args.model, regime=args.regime, rank=args.rank,
        max_steps=args.max_steps, max_train_seconds=args.max_train_seconds,
        target_modules=args.target_modules,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1))
    print("Wrote", args.out, "cells:", len(doc["cells"]), "bytes:", args.out.stat().st_size)
