"""One shuffled pass. Right padding cannot affect the preceding causal readout."""

import hashlib
import json
import os
import time
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoModel

curve = os.getenv("CURVE") == "1"
early = curve and os.getenv("RESUME") == "1000"
prefix = "early" if early else ("curve" if curve else "runs")
repo = os.environ["REPO"]
revision = os.environ["REV"]
api = HfApi(token=True)
assert api.dataset_info(repo).private


def fetch(name, ref=revision):
    return Path(hf_hub_download(repo, name, repo_type="dataset", revision=ref))


meta = json.loads(fetch("manifest.json").read_text())
train = fetch("train.jsonl")
assert hashlib.sha256(train.read_bytes()).hexdigest() == meta["train"]
rows = list(map(json.loads, train.read_text().splitlines()))
dev = list(map(json.loads, fetch("dev.jsonl").read_text().splitlines()))
assert len(rows) == 50000 and len(dev) == 2688
codes = meta["codes"]
torch.manual_seed(1616)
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


def predict(batch):
    width = max(len(r[0]) for r in batch)
    ids = torch.tensor([r[0] + [0] * (width - len(r[0])) for r in batch], device="cuda")
    pos = torch.tensor([len(r[0]) - 1 for r in batch], device="cuda")
    n = torch.tensor([r[2] for r in batch], device="cuda")
    k = max(r[2] for r in batch)
    h = model(input_ids=ids).last_hidden_state[
        torch.arange(len(batch), device="cuda"), pos
    ]
    logits = (h @ head[:k].T).float()
    return logits.masked_fill(
        torch.arange(k, device="cuda")[None, :] >= n[:, None], -torch.inf
    )


def restore(path):
    weights, state, cpu, gpu, cursor, rev = torch.load(
        path, weights_only=True, map_location="cpu"
    )
    assert rev == revision
    set_peft_model_state_dict(model, weights)
    opt.load_state_dict(state)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)
    return cursor


@torch.no_grad()
def save(cursor, evaluate):
    model.eval()
    folder = Path("output") / str(cursor)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "resume.pt"
    torch.save(
        (
            get_peft_model_state_dict(model),
            opt.state_dict(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state(),
            cursor,
            revision,
        ),
        path,
    )
    before = predict(dev[:4])
    assert restore(path) == cursor
    torch.testing.assert_close(predict(dev[:4]), before, rtol=0, atol=0)
    model.save_pretrained(folder, save_embedding_layers=False)
    if evaluate:
        correct = 0
        with (folder / "scores.jsonl").open("w") as f:
            for i in range(0, len(dev), 16):
                batch = dev[i : i + 16]
                for p, r in zip(
                    predict(batch).softmax(-1).tolist(), batch, strict=True
                ):
                    assert abs(sum(p) - 1) < 1e-5
                    correct += int(p.index(max(p)) == r[1])
                    print(json.dumps(p[: r[2]]), file=f)
        print("development", cursor, correct, "v1", sum(r[3] for r in dev))
    assert api.dataset_info(repo).private
    api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=folder,
        path_in_repo=f"{prefix}/{cursor}",
    )
    print("saved", cursor, flush=True)


cursor = 0
if os.getenv("RESUME"):
    cursor = restore(
        fetch("runs/" + os.environ["RESUME"] + "/resume.pt", os.environ["RESUME_REV"])
    )
if curve:
    assert cursor == (1000 if early else 5000)
    print("Restored", cursor, "and optimizer", len(opt.state), flush=True)
    assert len(opt.state) == 144
targets = list(range(5500, 10001, 500)) + [11000, 12000, 13000, 14000, 15000]
start = time.monotonic()
initial = cursor
stops = (12700, 15004) if curve else (1000, 5000, 12700, 25000, 35000, 50000)
if early:
    targets = list(range(1500, 5000, 500))
    stops = (5000,)
for stop in stops:
    if cursor >= stop:
        continue
    while cursor < stop:
        model.train()
        opt.zero_grad(set_to_none=True)
        group = sorted(
            rows[cursor : min(cursor + 16, stop)], key=lambda r: len(r[0]), reverse=True
        )
        offset = 0
        while offset < len(group):
            size = max(1, min(8, 4096 // len(group[offset][0])))
            batch = group[offset : offset + size]
            y = torch.tensor([r[1] for r in batch], device="cuda")
            loss = torch.nn.functional.cross_entropy(
                predict(batch), y, reduction="sum"
            ) / len(group)
            loss.backward()
            offset += len(batch)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        cursor += len(group)
        if cursor - initial <= 48 or cursor % 400 < 16:
            print(
                "trained",
                cursor,
                "norm",
                float(norm),
                "examples/s",
                (cursor - initial) / (time.monotonic() - start),
                "peak",
                torch.cuda.max_memory_allocated(),
            )
        if time.monotonic() - start > int(os.environ["STOP_SECONDS"]):
            save(cursor, cursor == stop)
            raise SystemExit
        if curve and targets and cursor >= targets[0]:
            targets.pop(0)
            if cursor != stop:
                save(cursor, True)
    save(cursor, True)
