"""Generate standalone private Colab notebooks for smoke, resume, and timed fixture pilots."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REVISIONS = {
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
}


def build_cells(model_id, pilot_steps=4, pilot_max_seconds=300):
    assert model_id in REVISIONS, f"Unknown model_id: {model_id}"
    cells = []

    def code(source):
        compile(source, "<smoke_resume>", "exec")
        cells.append(
            {
                "cell_type": "code",
                "metadata": {},
                "source": source.splitlines(True),
                "execution_count": None,
                "outputs": [],
            }
        )

    code(
        '''import importlib.util, json, platform, random, subprocess, sys, tempfile, time, traceback
import torch

assert torch.cuda.is_available(), "Select a free T4 GPU first"
print("GPU:", torch.cuda.get_device_name(0),
      "VRAM_GiB:", round(torch.cuda.get_device_properties(0).total_memory / 2**30, 3))
print("Python:", platform.python_version(),
      "torch:", torch.__version__, "cuda:", torch.version.cuda)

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
for pkg in ("fla", "causal_conv1d"):
    if importlib.util.find_spec(pkg) is not None:
        mod = __import__(pkg)
        print(pkg, "version:", getattr(mod, "__version__", "unknown"))
'''
    )

    code((ROOT / "kas_engine/prompts.py").read_text())

    code((ROOT / "experiments/tool_fixtures.py").read_text())

    code(
        f'''from collections import Counter
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft import get_peft_model_state_dict, set_peft_model_state_dict

MODEL_ID = {model_id!r}
REVISION = {REVISIONS[model_id]!r}
PILOT_STEPS = {int(pilot_steps)}
PILOT_MAX_SECONDS = {int(pilot_max_seconds)}

torch.manual_seed(2512)
torch.cuda.manual_seed_all(2512)
random.seed(2512)

t_load = time.monotonic()
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
labels, codes = alphabet(tok)
quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16,
)
base = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    device_map={{"": 0}},
    dtype=torch.float16,
    quantization_config=quant,
)
base.config.use_cache = False
model_class = type(base).__name__
layer_types = list(getattr(base.config, "layer_types", []))
print("Loaded:", MODEL_ID, "@", REVISION[:12],
      "class:", model_class,
      "use_cache:", base.config.use_cache,
      "layer_types:", dict(Counter(layer_types)) if layer_types else "uniform_full_attention")

model = get_peft_model(
    prepare_model_for_kbit_training(base),
    LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    ),
)
model.print_trainable_parameters()

adapted_names = [n for n, p in model.named_parameters() if p.requires_grad]
trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_count = sum(p.numel() for p in model.parameters())
module_suffixes = Counter(".".join(n.split(".")[-3:]) for n in adapted_names)
print("Adapted tensors:", len(adapted_names),
      "trainable_params:", trainable_count,
      "total_params:", total_count,
      "load_seconds:", round(time.monotonic() - t_load, 2),
      "mem_after_load_GiB:", round(torch.cuda.max_memory_allocated() / 2**30, 3))
print("Adapted module sample:", adapted_names[:4], "...", adapted_names[-2:])

# Save pristine initial adapter weights so Phases A, B, and C can each start clean
# without calling get_peft_model() multiple times on the same base model.
INIT_ADAPTER = {{k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}}
RESULTS = {{
    "model_id": MODEL_ID,
    "revision": REVISION,
    "model_class": model_class,
    "gpu": torch.cuda.get_device_name(0),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "transformers": transformers.__version__,
    "peft": peft.__version__,
    "bitsandbytes": bitsandbytes.__version__,
    "has_fla": importlib.util.find_spec("fla") is not None,
    "has_causal_conv1d": importlib.util.find_spec("causal_conv1d") is not None,
    "layer_types": dict(Counter(layer_types)) if layer_types else {{"full_attention": "all"}},
    "trainable_params": trainable_count,
    "total_params": total_count,
    "adapted_tensor_count": len(adapted_names),
    "use_cache_config": bool(base.config.use_cache),
    "load_seconds": round(time.monotonic() - t_load, 3),
    "mem_after_load_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
}}

def reset_adapter():
    set_peft_model_state_dict(model, {{k: v.clone() for k, v in INIT_ADAPTER.items()}})

def make_optim(lr=1e-4, total_steps=4):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: max(0.1, 1.0 - 0.5 * (s / max(1, total_steps)))
    )
    scaler = torch.amp.GradScaler("cuda")
    return params, opt, sched, scaler

def score_logits(x, n_opts=2):
    out = model(input_ids=x, use_cache=False, logits_to_keep=1)
    assert out.logits.shape == (x.shape[0], 1, out.logits.shape[-1]), out.logits.shape
    return out.logits[:, -1, codes[:n_opts]].float()
'''
    )

    code(
        '''# Phase A: Matched 2-step synthetic smoke (same 32 examples and hyperparams as make_smoke.py).
def synthetic_batch(i):
    a, b = i + 2, i + 1 if i % 2 else i + 3
    payload, keys = build_payload(
        {"red": a, "blue": b}, "choice",
        "Which box holds more items?", {"red": "red", "blue": "blue"}, labels
    )
    ids, repeated = encode_prompt(tok, payload, 1024)
    assert repeated
    return torch.tensor([ids], device="cuda"), torch.tensor([int(b > a)], device="cuda")

try:
    reset_adapter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(2512)
    torch.cuda.manual_seed_all(2512)

    params, optimizer, _, scaler = make_optim(lr=1e-4, total_steps=2)
    model.train()
    start = time.monotonic()
    tokens = 0
    step_losses = []
    grad_norms = []
    step_timings = []
    for step in range(2):
        t_step = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_tok = 0
        for i in range(16):
            x, target = synthetic_batch(16 * step + i)
            step_tok += x.numel()
            tokens += x.numel()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(score_logits(x, 2), target)
            assert torch.isfinite(loss), f"Non-finite loss at step {step}, i {i}: {loss}"
            step_loss += loss.item() / 16
            scaler.scale(loss / 16).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        assert norm.item() > 0, "Zero grad norm"
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        dt = time.monotonic() - t_step
        step_losses.append(round(step_loss, 6))
        grad_norms.append(round(norm.item(), 6))
        step_timings.append(dict(step=step, tokens=step_tok, seconds=round(dt, 3),
                                 tokens_per_second=round(step_tok / dt, 2)))
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_res = torch.cuda.max_memory_reserved() / 2**30

    model.eval()
    with tempfile.TemporaryDirectory() as d, torch.no_grad():
        # Divergent-prefix no-cache-leakage check (important for hybrid recurrent layers).
        x_q, _ = synthetic_batch(0)
        x_other, _ = synthetic_batch(15)
        x_other = torch.cat([x_other, x_other[:, -64:]], dim=1)
        l1 = score_logits(x_q, 2)
        _ = score_logits(x_other, 2)
        l2 = score_logits(x_q, 2)
        torch.testing.assert_close(l1, l2, rtol=1e-4, atol=1e-4)
        max_cache_diff = (l1 - l2).abs().max().item()

        # Adapter save, zero, reload parity check.
        before = score_logits(x, 2)
        path = d + "/adapter.pt"
        torch.save(get_peft_model_state_dict(model), path)
        assert any(p.count_nonzero().item() for n, p in model.named_parameters() if "lora_B" in n)
        for p in params:
            p.zero_()
        after_zero = score_logits(x, 2)
        zero_diff = (after_zero - before).abs().max().item()
        assert zero_diff > 0, "Zeroing adapter did not change logits"
        set_peft_model_state_dict(model, torch.load(path, weights_only=True))
        after_reload = score_logits(x, 2)
        torch.testing.assert_close(after_reload, before)
        reload_diff = (after_reload - before).abs().max().item()

    RESULTS["phase_a_smoke"] = dict(
        status="PASS",
        steps=2,
        examples=32,
        tokens=tokens,
        seconds=round(elapsed, 3),
        tokens_per_second=round(tokens / elapsed, 2),
        peak_alloc_GiB=round(peak_alloc, 3),
        peak_reserved_GiB=round(peak_res, 3),
        step_losses=step_losses,
        grad_norms=grad_norms,
        step_timings=step_timings,
        adapter_restore=True,
        zero_logit_diff=round(zero_diff, 6),
        reload_logit_diff=float(reload_diff),
        no_cache_leak_max_diff=float(max_cache_diff),
    )
    print("PHASE_A:", json.dumps(RESULTS["phase_a_smoke"], indent=2))
except Exception as e:
    RESULTS["phase_a_smoke"] = dict(status="FAIL", error=repr(e), traceback=traceback.format_exc())
    print("PHASE_A FAILED:", repr(e))
    traceback.print_exc()
'''
    )

    code(
        '''# Phase B: Real checkpoint resume test (adapter, optimizer, scaler, scheduler, RNG, cursor).
if "synthetic_batch" not in globals():
    def synthetic_batch(i):
        a, b = i + 2, i + 1 if i % 2 else i + 3
        payload, keys = build_payload(
            {"red": a, "blue": b}, "choice",
            "Which box holds more items?", {"red": "red", "blue": "blue"}, labels
        )
        ids, repeated = encode_prompt(tok, payload, 1024)
        assert repeated
        return torch.tensor([ids], device="cuda"), torch.tensor([int(b > a)], device="cuda")

def save_checkpoint(path, model, optimizer, scaler, scheduler, cursor, step, tokens_seen, history):
    torch.save({
        "model_id": MODEL_ID,
        "revision": REVISION,
        "adapter": {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()},
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "scheduler": scheduler.state_dict(),
        "py_rng": random.getstate(),
        "torch_rng": torch.get_rng_state().cpu().clone(),
        "cuda_rng": [s.cpu().clone() for s in torch.cuda.get_rng_state_all()],
        "cursor": cursor,
        "step": step,
        "tokens_seen": tokens_seen,
        "history": list(history),
    }, path)

def run_resume_steps(params, optimizer, scaler, scheduler, order, start_step, end_step, grad_accum=8):
    model.train()
    logs = []
    tokens = 0
    for step in range(start_step, end_step):
        cursor = step * grad_accum
        rng_probe = (round(random.random(), 8), round(torch.rand(1, device="cuda").item(), 8))
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for j in range(grad_accum):
            idx = order[cursor + j]
            x, target = synthetic_batch(idx)
            tokens += x.numel()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(score_logits(x, 2), target)
            assert torch.isfinite(loss)
            step_loss += loss.item() / grad_accum
            scaler.scale(loss / grad_accum).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        lr_used = optimizer.param_groups[0]["lr"]
        scheduler.step()
        logs.append(dict(
            step=step,
            cursor_next=cursor + grad_accum,
            loss=step_loss,
            grad_norm=norm.item(),
            lr=lr_used,
            scaler_scale=scaler.get_scale(),
            rng_probe=rng_probe,
        ))
    return logs, tokens

try:
    reset_adapter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(777)
    torch.cuda.manual_seed_all(777)
    random.seed(777)

    grad_accum = 8
    order = list(range(32))
    random.shuffle(order)

    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        ckpt_path = d + "/resume_step2.pt"
        params, opt_a, sched_a, scaler_a = make_optim(lr=1e-4, total_steps=4)
        logs_01, tok_01 = run_resume_steps(params, opt_a, scaler_a, sched_a, order, 0, 2, grad_accum)
        save_checkpoint(ckpt_path, model, opt_a, scaler_a, sched_a,
                        cursor=2 * grad_accum, step=2, tokens_seen=tok_01, history=logs_01)

        # Uninterrupted continuation: steps 2..3
        logs_23_ref, tok_23_ref = run_resume_steps(params, opt_a, scaler_a, sched_a, order, 2, 4, grad_accum)
        ref_adapter = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        model.eval()
        with torch.no_grad():
            eval_x, _ = synthetic_batch(order[-1])
            ref_logits = score_logits(eval_x, 2).cpu().clone()

        # Simulate fresh process state: zero weights, perturb RNG, brand-new optimizer/scaler/scheduler.
        with torch.no_grad():
            for p in params:
                p.zero_()
        random.seed(99999)
        torch.manual_seed(99999)
        torch.cuda.manual_seed_all(99999)
        params2, opt_b, sched_b, scaler_b = make_optim(lr=9e-4, total_steps=4)
        del opt_a, sched_a, scaler_a

        ckpt = torch.load(ckpt_path, weights_only=False)
        set_peft_model_state_dict(model, ckpt["adapter"])
        opt_b.load_state_dict(ckpt["optimizer"])
        scaler_b.load_state_dict(ckpt["scaler"])
        sched_b.load_state_dict(ckpt["scheduler"])
        random.setstate(ckpt["py_rng"])
        torch.set_rng_state(ckpt["torch_rng"].cpu().to(torch.uint8))
        torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in ckpt["cuda_rng"]])
        start_step = ckpt["step"]
        assert start_step == 2 and ckpt["cursor"] == 2 * grad_accum
        # Confirm optimizer still references live model params.
        live_ids = {id(p) for p in params2}
        opt_ids = {id(p) for g in opt_b.param_groups for p in g["params"]}
        assert live_ids == opt_ids

        logs_23_res, tok_23_res = run_resume_steps(params2, opt_b, scaler_b, sched_b, order, start_step, 4, grad_accum)
        res_adapter = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
        model.eval()
        with torch.no_grad():
            res_logits = score_logits(eval_x, 2).cpu().clone()

        # Verify parity across RNG, cursor, LR, scaler, loss, grad_norm, weights, and logits.
        assert tok_23_res == tok_23_ref
        max_loss_diff = max(abs(a["loss"] - b["loss"]) for a, b in zip(logs_23_ref, logs_23_res))
        max_grad_diff = max(abs(a["grad_norm"] - b["grad_norm"]) for a, b in zip(logs_23_ref, logs_23_res))
        max_lr_diff = max(abs(a["lr"] - b["lr"]) for a, b in zip(logs_23_ref, logs_23_res))
        max_weight_diff = max((ref_adapter[k] - res_adapter[k]).abs().max().item() for k in ref_adapter)
        max_logit_diff = (ref_logits - res_logits).abs().max().item()
        rng_exact = all(a["rng_probe"] == b["rng_probe"] for a, b in zip(logs_23_ref, logs_23_res))
        scaler_exact = all(a["scaler_scale"] == b["scaler_scale"] for a, b in zip(logs_23_ref, logs_23_res))
        cursor_exact = all(a["cursor_next"] == b["cursor_next"] for a, b in zip(logs_23_ref, logs_23_res))
        assert rng_exact, f"RNG mismatch: {logs_23_ref} vs {logs_23_res}"
        assert scaler_exact, "Scaler scale mismatch"
        assert cursor_exact, "Cursor mismatch"
        assert max_lr_diff == 0.0, f"LR mismatch: {max_lr_diff}"
        torch.testing.assert_close(res_logits, ref_logits, rtol=1e-3, atol=1e-3)
        assert max_loss_diff < 1e-3, f"Loss mismatch: {max_loss_diff}"
        assert max_weight_diff < 1e-4, f"Weight mismatch: {max_weight_diff}"

    elapsed = time.monotonic() - t0
    RESULTS["phase_b_resume"] = dict(
        status="PASS",
        total_seconds=round(elapsed, 3),
        tokens_ran=tok_01 + tok_23_ref + tok_23_res,
        peak_alloc_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        peak_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 3),
        rng_exact=rng_exact,
        scaler_exact=scaler_exact,
        cursor_exact=cursor_exact,
        max_lr_diff=max_lr_diff,
        max_loss_diff=float(max_loss_diff),
        max_grad_diff=float(max_grad_diff),
        max_weight_diff=float(max_weight_diff),
        max_logit_diff=float(max_logit_diff),
        note="Fresh optimizer/scaler/scheduler/RNG/cursor loaded from disk tempfile inside same Python process.",
    )
    print("PHASE_B:", json.dumps(RESULTS["phase_b_resume"], indent=2))
except Exception as e:
    RESULTS["phase_b_resume"] = dict(status="FAIL", error=repr(e), traceback=traceback.format_exc())
    print("PHASE_B FAILED:", repr(e))
    traceback.print_exc()
'''
    )

    code(
        '''# Phase C: Time-bounded fixture pilot (synthetic tool policies only, NEVER benchmark claims).
def encode_fixture_row(row):
    q = row["questions"]["action"]
    payload, keys = build_payload(row["state"], q["type"], q["instructions"], q["criteria"], labels)
    ids, repeated = encode_prompt(tok, payload, 1024)
    assert repeated
    target_idx = keys.index(row["expected"]["action"])
    return torch.tensor([ids], device="cuda"), torch.tensor([target_idx], device="cuda"), len(keys)

def eval_fixture_slice(rows):
    model.eval()
    total_loss, correct, tokens = 0.0, 0, 0
    with torch.no_grad():
        for row in rows:
            x, target, n_opts = encode_fixture_row(row)
            tokens += x.numel()
            with torch.autocast("cuda", dtype=torch.float16):
                lg = score_logits(x, n_opts)
                loss = torch.nn.functional.cross_entropy(lg, target)
            total_loss += loss.item()
            correct += int(lg.argmax(dim=-1).item() == target.item())
    return dict(n=len(rows), loss=round(total_loss / len(rows), 4),
                acc=round(correct / len(rows), 4), correct=correct, tokens=tokens)

try:
    reset_adapter()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(2512)
    torch.cuda.manual_seed_all(2512)
    random.seed(2512)

    train_rows = generate("train", seed=2512)
    dev_rows = generate("dev", seed=2512)
    dev_slice = dev_rows[:32]
    # Sanity check disjoint tool families.
    def _tools(rs):
        return {t["name"] for r in rs for t in r["state"]["tools"]}
    assert _tools(train_rows).isdisjoint(_tools(dev_rows))

    grad_accum = 16
    params, optimizer, scheduler, scaler = make_optim(lr=1e-4, total_steps=PILOT_STEPS)

    t_pilot = time.monotonic()
    dev_before = eval_fixture_slice(dev_slice)
    t_train = time.monotonic()
    model.train()
    train_tokens = 0
    step_logs = []
    stopped_early = False
    for step in range(PILOT_STEPS):
        if step > 0 and (time.monotonic() - t_pilot) >= PILOT_MAX_SECONDS:
            stopped_early = True
            break
        t_step = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_tok = 0
        for j in range(grad_accum):
            row = train_rows[step * grad_accum + j]
            x, target, n_opts = encode_fixture_row(row)
            step_tok += x.numel()
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(score_logits(x, n_opts), target)
            assert torch.isfinite(loss), f"Non-finite fixture loss at step {step}, j {j}"
            step_loss += loss.item() / grad_accum
            scaler.scale(loss / grad_accum).backward()
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        torch.cuda.synchronize()
        train_tokens += step_tok
        dt = time.monotonic() - t_step
        step_logs.append(dict(
            step=step,
            loss=round(step_loss, 4),
            grad_norm=round(norm.item(), 4),
            tokens=step_tok,
            seconds=round(dt, 2),
            tokens_per_second=round(step_tok / dt, 2),
        ))
    train_elapsed = time.monotonic() - t_train
    dev_after = eval_fixture_slice(dev_slice)
    RESULTS["phase_c_pilot"] = dict(
        status="PASS",
        fixture_only_not_benchmark=True,
        steps_completed=len(step_logs),
        steps_requested=PILOT_STEPS,
        stopped_early=stopped_early,
        train_examples=len(step_logs) * grad_accum,
        train_tokens=train_tokens,
        train_seconds=round(train_elapsed, 3),
        train_tokens_per_second=round(train_tokens / train_elapsed, 2) if train_elapsed > 0 else 0,
        total_pilot_seconds=round(time.monotonic() - t_pilot, 3),
        peak_alloc_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        peak_reserved_GiB=round(torch.cuda.max_memory_reserved() / 2**30, 3),
        dev_before=dev_before,
        dev_after=dev_after,
        step_logs=step_logs,
    )
    print("PHASE_C:", json.dumps(RESULTS["phase_c_pilot"], indent=2))
except Exception as e:
    RESULTS["phase_c_pilot"] = dict(status="FAIL", error=repr(e), traceback=traceback.format_exc())
    print("PHASE_C FAILED:", repr(e))
    traceback.print_exc()

print("=== FULL_SUMMARY_JSON ===")
print(json.dumps(RESULTS, indent=2))
'''
    )
    return cells


def write_notebook(model_id, out_path, pilot_steps=4, pilot_max_seconds=300):
    doc = {
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": build_cells(model_id, pilot_steps=pilot_steps, pilot_max_seconds=pilot_max_seconds),
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1))
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", choices=sorted(REVISIONS))
    parser.add_argument("--out", default=None)
    parser.add_argument("--pilot-steps", type=int, default=4)
    parser.add_argument("--pilot-max-seconds", type=int, default=300)
    args = parser.parse_args()
    default_name = {
        "Qwen/Qwen3-4B": "work/Kas_v2_qwen3_smoke_resume.ipynb",
        "Qwen/Qwen3.5-4B": "work/Kas_v2_qwen35_smoke_resume.ipynb",
    }[args.model]
    out = Path(args.out) if args.out else ROOT / default_name
    write_notebook(args.model, out, args.pilot_steps, args.pilot_max_seconds)
    print("Wrote", out)
