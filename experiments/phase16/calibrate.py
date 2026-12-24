"""Fit on the existing procedural panel only. Compare on unused MMLU validation subjects."""

import json
from collections import Counter

import numpy as np
from huggingface_hub import hf_hub_download

from experiments.phase3.prepare import candidates, eligible, read, screen
from experiments.phase16.launch import REPO, ROOT
from kas_engine.prompts import alphabet, build_payload, messages_for, render

OUT = ROOT / "curve"
SUBJECTS = [
    "high_school_us_history",
    "us_foreign_policy",
    "machine_learning",
    "college_chemistry",
    "formal_logic",
    "high_school_european_history",
    "high_school_world_history",
]


def scale(p, t):
    x = np.log(np.maximum(p, 1e-40)) / t
    a = np.exp(x - x.max(axis=1, keepdims=True))
    return a / a.sum(axis=1, keepdims=True)


def metrics(p, g):
    hit = p.argmax(1) == g
    c = p.max(1)
    y = p[np.arange(len(g)), g]
    return {
        "n": len(g),
        "correct": int(hit.sum()),
        "confidence": float(c.mean()),
        "loss": float(-np.log(y).mean()),
        "brier": float(((p * p).sum(1) - 2 * y + 1).mean()),
        "ece": float(
            sum(
                abs((c - hit)[np.minimum((c * 10).astype(int), 9) == i].sum())
                for i in range(10)
            )
            / len(g)
        ),
    }


def fit():
    dev = read(ROOT / "dev.jsonl")
    gold = np.array([x[1] for x in dev])
    temps = {}
    for name, probs in [
        ("v1", [r[2] for r in read(ROOT / "baseline.jsonl")]),
        (
            "5k",
            read(hf_hub_download(REPO, "runs/5000/scores.jsonl", repo_type="dataset")),
        ),
    ]:
        x = np.full((len(gold), 5), -np.inf)
        for i, (v, r) in enumerate(zip(probs, dev, strict=True)):
            assert len(v) == r[2]
            x[i, : len(v)] = np.log(v)

        def loss(t, x=x):
            return np.mean(
                np.log(np.exp(x / t).sum(1)) - x[np.arange(len(gold)), gold] / t
            )

        temps[name] = float(min(np.geomspace(0.5, 30, 1001), key=loss))
    (OUT / "temperatures.json").write_text(json.dumps(temps, indent=2))
    return temps


def select(extra=False):
    prev = [
        r
        for f in ["phase3/rows", "phase4/rows", "phase5/rows", "phase15/items"]
        for r in read("work/" + f + ".jsonl")
    ]
    assert not set(SUBJECTS).intersection(r["domain"] for r in prev)
    subjects = (
        SUBJECTS
        if not extra
        else {r["domain"] for r in prev if r["source"] == "cais/mmlu"}
    )
    if extra:
        prev += read(ROOT / "curve/fresh.jsonl")
    pool = sorted(
        [r for r in candidates(subjects) if r["source"] == "cais/mmlu" and eligible(r)],
        key=lambda r: r["id"],
    )
    accept = screen(pool, prev)
    rows = [r for r in pool if accept(r)]
    print(Counter(r["domain"] for r in rows))
    (OUT / "fresh.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def load_candidate(name, adapter=None):
    import mlx.core as mx
    from mlx import nn
    from mlx_lm import load

    model, tok = load("work/kas-4b" if name == "v1" else "work/gate4/base")
    if name == "5k" or adapter is not None:
        w = mx.load(
            str(adapter)
            if adapter is not None
            else hf_hub_download(
                REPO, "runs/5000/adapter_model.safetensors", repo_type="dataset"
            )
        )
        assert len(w) == 144

        class Adapt(nn.Module):
            def __init__(self, linear, key):
                super().__init__()
                self.linear = linear
                self.a = w[key + ".lora_A.weight"]
                self.b = w[key + ".lora_B.weight"]

            def __call__(self, x):
                return self.linear(x) + (
                    (x.astype(mx.float32) @ self.a.T @ self.b.T) * 2
                ).astype(x.dtype)

        for i, layer in enumerate(model.model.layers):
            att = layer.self_attn
            for proj in ("q_proj", "v_proj"):
                setattr(
                    att,
                    proj,
                    Adapt(
                        getattr(att, proj),
                        f"base_model.model.layers.{i}.self_attn.{proj}",
                    ),
                )
    return model, tok


def score(name, rows, *, adapter=None, output=None):
    import mlx.core as mx

    model, tok = load_candidate(name, adapter)
    labels, codes = alphabet(tok)
    head = model.model.embed_tokens.weight[mx.array(codes[:4])]
    result = []
    for index, row in enumerate(rows):
        if adapter is not None and index % 50 == 0:
            print("Scoring", index, "of", len(rows), flush=True)
        q = row["questions"]["q"]
        payload, keys = build_payload(
            {}, "choice", q["instructions"], q["criteria"], labels
        )
        assert keys == list("ABCD")
        ids = tok.encode(
            render(tok, messages_for(payload, True)), add_special_tokens=False
        )
        logits = model.model(mx.array([ids]))[0, -1] @ head.T
        result.append(mx.softmax(logits.astype(mx.float32)).tolist())
    ((output or OUT) / (name + ".json")).write_text(json.dumps(result))
    return np.array(result)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    import sys

    extra = "--extra" in sys.argv
    if extra:
        OUT = ROOT / "curve/extra"
        OUT.mkdir(exist_ok=True)
    temps = fit()
    print(temps)
    rows = select(extra)
    g = np.array(["ABCD".index(r["expected"]["q"]) for r in rows])
    results = {}
    for name, t in temps.items():
        p = score(name, rows)
        results[name] = [metrics(p, g), metrics(scale(p, t), g)]
        print(name, results[name])
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
