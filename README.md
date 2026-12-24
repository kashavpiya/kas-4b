# kas-4b

Decision Index v0.2.1 submission — [kpiya/kas-4b](https://huggingface.co/kpiya/kas-4b)  
Qwen/Qwen3-4B fine-tuned with LoRA · **Score: 40.1**  
**Run it locally (Mac / Windows / Linux):** [kpiya/kas-4b-GGUF](https://huggingface.co/kpiya/kas-4b-GGUF) · `ollama run hf.co/kpiya/kas-4b-GGUF:Q4_K_M`

---

## Release status

**Kas-4B v1 remains the official release.** The v2 study closed on 24 December 2026. The candidate adapters remain research checkpoints. See the [research summary](research.md), [technical report](TECHNICAL_REPORT.md) and [reproduction guide](experiments/phase16/REPRODUCE.md).

## Decision Index 0.2.1 — Competitive Landscape

Includes models currently on the board and all pending PR submissions as of 2026-10-04.

### Large models (20B+)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'xyChart': {'plotColorPalette': '#4A90D9'}}}}%%
xychart-beta
    title "Score — 20B+ models"
    x-axis ["Torchcast 27B", "Clef", "Matilda 27B", "Jev", "Blink 26B", "Rune 26B", "Vega 27B", "Xor 26B"]
    y-axis "Decision Index" 0 --> 70
    bar [65.0, 61.98, 59.59, 57.9, 57.48, 57.44, 56.47, 56.08]
```

### Mid-size models (9B–12B)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'xyChart': {'plotColorPalette': '#6DAF6D'}}}}%%
xychart-beta
    title "Score — 9B–12B models"
    x-axis ["JADE", "AJev 12B", "Lux 9B", "Scion 9B"]
    y-axis "Decision Index" 0 --> 70
    bar [53.16, 52.22, 46.26, 45.9]
```

### 4B models

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'xyChart': {'plotColorPalette': '#A0A0A0,#A0A0A0,#A0A0A0,#FF4B4B,#A0A0A0'}}}}%%
xychart-beta
    title "Score — 4B models"
    x-axis ["ezjev-4b", "Nox 4B", "intelif 4B", "kas-4b ★", "Tev1-4B"]
    y-axis "Decision Index" 0 --> 70
    bar [51.15, 43.77, 31.77, 40.1, 29.2]
```

### Small models (sub-4B)

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'xyChart': {'plotColorPalette': '#9E9E9E'}}}}%%
xychart-beta
    title "Score — sub-4B models"
    x-axis ["RSI-Jev 3B", "EXAONE 1.2B", "Sol 2B", "RSI-Jev 2B", "Sifr 0.8B", "Bekko 400M", "Eos 0.8B", "Kodiak 1B", "Kai 0.6B", "Bekko 68M", "Bekko 17M"]
    y-axis "Decision Index" 0 --> 70
    bar [38.38, 30.29, 29.53, 28.31, 26.88, 21.87, 20.15, 18.69, 16.29, 12.83, 7.37]
```

### Full table

| # | Model | Score | Params | Status |
|---|---|---:|---|---|
| 1 | [Torchcast Decision 27B](https://huggingface.co/torchcast-ai/torchcast-decision-27b) | 65.00 | 27B | PR #58 |
| 2 | [Clef](https://huggingface.co/Cloudflare/clef) | 61.98 | — | PR #54 |
| 3 | [Matilda Jev](https://huggingface.co/Maincode/matilda-jev-v1.3) | 59.59 | 27B | PR #42 |
| 4 | Jev | 57.90 | — | on board |
| 5 | [Blink v0.3 26B-A4B](https://huggingface.co/PixilabAI/Blink-v0.3-26B-A4B-NVFP4) | 57.48 | 26B | PR #47 |
| 6 | Surogate Rune 26B-A4B v3 | 57.44 | 26B | on board |
| 7 | [Decision 2.0 Vega 27B](https://huggingface.co/vllm-sr/Decision-2.0-Vega-27B) | 56.47 | 27B | PR #48 |
| 8 | [Xor 26B-A4B](https://huggingface.co/juspay/Xor-26B-A4B) | 56.08 | 26B | PR #40 |
| 9 | [JADE](https://huggingface.co/theunnecessarythings/JADE) | 53.16 | — | PR #45 |
| 10 | [AJev lora5 12B](https://huggingface.co/andyzhang232/ajev-gemma4-12b-lora5) | 52.22 | 12B | PR #53 |
| 11 | [ezjev-4b-s2](https://huggingface.co/everettjf/ezjev-4b-s2) | 51.15 | 4B | PR #55 |
| 12 | [Decision 2.0 Lux 9B](https://huggingface.co/vllm-sr/Decision-2.0-Lux-9B) | 46.26 | 9B | PR #48 |
| 13 | Scion v4 | 45.90 | 9B | on board |
| 14 | [Decision 2.0 Nox 4B](https://huggingface.co/vllm-sr/Decision-2.0-Nox-4B) | 43.77 | 4B | PR #48 |
| **15** | **[kas-4b ★](https://huggingface.co/kpiya/kas-4b)** | **40.10** | **4B** | **PR #59** |
| 16 | [RSI-Jev v5.0-VL 3B](https://huggingface.co/shgao/rsi-jev-v5.0-vl-3b) | 38.38 | 3B | PR #51 |
| 17 | [intelif-qwen3-4b](https://huggingface.co/UserMoonlight/intelif-qwen3-4b) | 31.77 | 4B | PR #46 |
| 18 | [EXAONE-4.0-1.2B-JEV v0.3](https://huggingface.co/carrtesy/exaone-jev-1.2b-v0.3) | 30.29 | 1.2B | PR #43 |
| 19 | [Decision 2.0 Sol 2B](https://huggingface.co/vllm-sr/Decision-2.0-Sol-2B) | 29.53 | 2B | PR #48 |
| 20 | Tev1-4B | 29.20 | 4B | on board |
| 21 | [RSI-Jev v4.0-VL 2B](https://huggingface.co/shgao/rsi-jev-v4.0-vl-qwen3.5-2b) | 28.31 | 2B | PR #44 |
| 22 | [Sifr 0.8B v3.1](https://huggingface.co/mohamedlotfy50/sifr-0.8b-v3.1) | 26.88 | 0.8B | PR #41 |
| 23 | [Bekko 400M](https://huggingface.co/hotchpotch/bekko-system-one-v0-400m) | 21.87 | 400M | PR #56 |
| 24 | [Decision 2.0 Eos 0.8B](https://huggingface.co/vllm-sr/Decision-2.0-Eos-0.8B) | 20.15 | 0.8B | PR #48 |
| 25 | [Kodiak-v0.2-1B](https://huggingface.co/cortex-agent-llc/kodiak-v0.2-1b-accuracy) | 18.69 | 1B | PR #49 |
| 26 | [Decision 2.0 Kai 0.6B](https://huggingface.co/vllm-sr/Decision-2.0-Kai-0.6B) | 16.29 | 0.6B | PR #48 |
| 27 | [Bekko 68M](https://huggingface.co/hotchpotch/bekko-system-one-v0-68m) | 12.83 | 68M | PR #56 |
| 28 | [Bekko 17M](https://huggingface.co/hotchpotch/bekko-system-one-v0-17m) | 7.37 | 17M | PR #56 |

*Snapshot: 2026-10-04. Pending PRs not yet merged by maintainer.*

---

## kas-4b Details

| | |
|---|---|
| Base model | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |
| Method | LoRA r64/α128, 2 epochs, LR 1e-4, bs16, 4096 tok |
| Recipe | Inspired by [Scion](https://github.com/sinanuozdemir/ai-experiments/tree/main/experiments/scion) |
| Score | 40.1 (raw 54.18) |
| Latency | 39.2ms median, 546ms p95 |
| Hardware | RTX PRO 6000 Blackwell (HF Jobs) |

Model: [kpiya/kas-4b](https://huggingface.co/kpiya/kas-4b) · GGUF: [kpiya/kas-4b-GGUF](https://huggingface.co/kpiya/kas-4b-GGUF) · Results: [kpiya/decision-index-results](https://huggingface.co/datasets/kpiya/decision-index-results/tree/main/runs/kas-4b)

---

## Run Locally

Quantized GGUF builds for llama.cpp, Ollama and LM Studio. Works on Apple Silicon Macs, Windows and Linux.

| File | Quant | Size | Notes |
|---|---|---:|---|
| [`kas-4b-Q4_K_M.gguf`](https://huggingface.co/kpiya/kas-4b-GGUF/blob/main/kas-4b-Q4_K_M.gguf) | Q4_K_M | 2.3 GB | Recommended |
| [`kas-4b-Q8_0.gguf`](https://huggingface.co/kpiya/kas-4b-GGUF/blob/main/kas-4b-Q8_0.gguf) | Q8_0 | 4.0 GB | Near-lossless |
| [`kas-4b-BF16.gguf`](https://huggingface.co/kpiya/kas-4b-GGUF/blob/main/kas-4b-BF16.gguf) | BF16 | 7.5 GB | Full precision |

```bash
# Ollama
ollama run hf.co/kpiya/kas-4b-GGUF:Q4_K_M

# llama.cpp
llama-cli -hf kpiya/kas-4b-GGUF:Q4_K_M
```

**LM Studio:** search `kpiya/kas-4b-GGUF` and pick a quant.

Like Qwen3, the model emits a `<think>` block by default; add `/no_think` to a prompt to skip it. The Decision Index score comes from the logit-scoring engine in `kas_engine/`, not from free-form chat.

---

## 4B Model Comparison — Where kas-4b Leads and Trails

Per-area breakdown against all 4B submissions on the Decision Index 0.2.1.

| Area | ezjev-4b (51.2) | Nox 4B (43.8) | **kas-4b (40.1)** | intelif-4B (31.8) |
|---|---:|---:|---:|---:|
| Tools & Automation | 69.9 | 60.1 | **49.0** | 51.0 |
| Retrieval & Classification | 56.3 | 52.4 | **40.4** | 39.6 |
| Knowledge & Reasoning | 33.5 | 27.6 | **39.5** | 18.3 |
| Language Understanding | 60.2 | 48.6 | **35.2** | 31.1 |
| Arts & Human Taste | 28.8 | 25.8 | **37.7** | 17.8 |

**kas-4b leads the 4B tier on:**
- Knowledge & Reasoning (39.5) — highest of all 4B models; higher LoRA rank (r64) likely helps on harder reasoning tasks
- Arts & Human Taste (37.7) — highest of all 4B models by a wide margin

**kas-4b trails on:**
- Language Understanding (35.2) — 13–25 points behind ezjev and Nox; language-heavy fine-tuning data favors those models
- Tools & Automation (49.0) — behind ezjev (69.9) and Nox (60.1)

**Profile:** the most balanced 4B model on the benchmark — consistent across all five areas rather than peaking on one or two.
