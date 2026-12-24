"""Standalone L4 forward, optimizer, resume and throughput probe."""

import base64
import json
import os
import time
import zlib

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoModel

torch.manual_seed(1616)
codes, rows = json.loads(zlib.decompress(base64.b64decode(os.environ["SAMPLE"])))
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())
base = AutoModel.from_pretrained(
    "Qwen/Qwen3-4B",
    revision="1cfa9a7208912126459214e8b04321603b3df60c",
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa",
).cuda()
base.config.use_cache = False
base.gradient_checkpointing_enable(
    gradient_checkpointing_kwargs={"use_reentrant": False}
)
model = get_peft_model(
    base, LoraConfig(r=64, lora_alpha=128, target_modules=["q_proj", "v_proj"])
)
model.print_trainable_parameters()
head = base.embed_tokens.weight[codes].detach()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)


def score(row):
    ids, _y, n = row
    h = model(input_ids=torch.tensor([ids], device="cuda")).last_hidden_state[:, -1]
    return (h @ head[:n].T).float()


def step(batch):
    model.train()
    opt.zero_grad(set_to_none=True)
    for row in batch:
        loss = torch.nn.functional.cross_entropy(
            score(row), torch.tensor([row[1]], device="cuda")
        )
        (loss / len(batch)).backward()
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0, error_if_nonfinite=True
    )
    opt.step()
    torch.cuda.synchronize()
    print("step", len(batch), float(norm), torch.cuda.max_memory_allocated())


step(rows[:16])
torch.save(
    (
        get_peft_model_state_dict(model),
        opt.state_dict(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state(),
        16,
    ),
    "resume.pt",
)
model.eval()
with torch.no_grad():
    ref = score(rows[1])
start = time.monotonic()
step(rows[16:])
elapsed = time.monotonic() - start
weights, state, cpu, gpu, cursor = torch.load("resume.pt", weights_only=True)
set_peft_model_state_dict(model, weights)
opt.load_state_dict(state)
torch.set_rng_state(cpu.cpu())
torch.cuda.set_rng_state(gpu.cpu())
model.eval()
with torch.no_grad():
    torch.testing.assert_close(score(rows[1]), ref, rtol=0, atol=0)
print(
    "PASS",
    cursor,
    "seconds",
    elapsed,
    "tokens_per_second",
    sum(len(r[0]) for r in rows[16:]) / elapsed,
)
