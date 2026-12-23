"""Generate a standalone, private Colab smoke test from the shared serializer."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def code(source):
    compile(source, "<smoke>", "exec")
    cells.append(dict(cell_type="code", metadata={}, source=source.splitlines(True),
                      execution_count=None, outputs=[]))


code('''import sys, subprocess, torch
assert torch.cuda.is_available(), "Select a free T4 GPU first"
print(torch.cuda.get_device_name(), torch.__version__)
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                       "transformers==5.27.1", "peft>=0.18", "accelerate", "bitsandbytes>=0.48"])
''')
code((ROOT / "kas_engine/prompts.py").read_text())
code('''import time, tempfile
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from peft import get_peft_model_state_dict, set_peft_model_state_dict

torch.manual_seed(2512)
model_id = "Qwen/Qwen3-4B"  # Change in a fresh runtime for the second candidate.
revision = {"Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
            "Qwen/Qwen3.5-4B": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"}[model_id]
tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
labels, codes = alphabet(tok)
quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                           bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
    device_map={"": 0}, dtype=torch.float16, quantization_config=quant)
base.config.use_cache = False
model = get_peft_model(prepare_model_for_kbit_training(base),
    LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj","v_proj"], task_type="CAUSAL_LM"))
model.print_trainable_parameters()
''')
code('''# Synthetic fixtures only. No uploads or benchmark training.
def batch(i):
    a, b = i+2, i+1 if i%2 else i+3
    payload, keys = build_payload({"red":a,"blue":b}, "choice",
        "Which box holds more items?", {"red":"red","blue":"blue"}, labels)
    ids, repeated = encode_prompt(tok, payload, 1024)
    assert repeated
    return torch.tensor([ids], device="cuda"), torch.tensor([int(b>a)], device="cuda")

def logits(x):
    return model(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1, codes[:2]].float()

optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
scaler = torch.amp.GradScaler("cuda")
model.train()
start = time.monotonic()
tokens = 0
for step in range(2):
    optimizer.zero_grad(set_to_none=True)
    for i in range(16):
        x, target = batch(16*step+i)
        tokens += x.numel()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(logits(x), target)
        assert torch.isfinite(loss)
        scaler.scale(loss / 16).backward()
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    assert norm.item() > 0
    scaler.step(optimizer)
    scaler.update()
torch.cuda.synchronize()
elapsed = time.monotonic()-start
model.eval()
with tempfile.TemporaryDirectory() as d, torch.no_grad():
    before = logits(x)
    path = d + "/adapter.pt"
    torch.save(get_peft_model_state_dict(model), path)
    params = [p for p in model.parameters() if p.requires_grad]
    assert any(p.count_nonzero().item() for n,p in model.named_parameters() if "lora_B" in n)
    for p in params:
        p.zero_()
    set_peft_model_state_dict(model, torch.load(path, weights_only=True))
    torch.testing.assert_close(logits(x), before)
print(dict(model=model_id, steps=2, tokens=tokens, seconds=elapsed,
           tokens_per_second=tokens/elapsed, peak_GiB=torch.cuda.max_memory_allocated()/2**30,
           adapter_restore=True))
''')
if __name__ == "__main__":
    doc = dict(nbformat=4, nbformat_minor=4, cells=cells,
               metadata={"accelerator":"GPU", "colab":{"gpuType":"T4"},
                         "kernelspec":{"name":"python3","display_name":"Python 3"}})
    (ROOT / "work").mkdir(exist_ok=True)
    (ROOT / "work/Kas_v2_smoke.ipynb").write_text(json.dumps(doc, indent=1))
