"""Frozen four-way local MLX comparison. Use validation splits only."""

import hashlib
import json
import random
import time
from pathlib import Path

import duckdb
import numpy as np
from huggingface_hub import hf_hub_download

from experiments.phase3.prepare import eligible, grams, screen
from experiments.phase15.design import V1, WEIGHT, sha
from experiments.phase16.calibrate import OUT, REPO, ROOT, read
from experiments.phase16.calibrate_4008 import DEST, REV, fit
from experiments.phase16.panel import panel
from kas_engine.prompts import alphabet, build_payload, messages_for, render

DIR = ROOT / "headtohead"
ARC = ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453")
SOURCES = {
    "challenge": (*ARC, "ARC-Challenge", 200),
    "easy": (*ARC, "ARC-Easy", 200),
    "openbook": (
        "allenai/openbookqa",
        "388097ea7776314e93a529163e0fea805b8a6454",
        "main",
        200,
    ),
    "hellaswag": (
        "Rowan/hellaswag",
        "218ec52e09a7e7462a5400043bb9a69a41d06b76",
        "data",
        400,
    ),
}
SEED = 4008


def source(repo, rev, file):
    return Path(hf_hub_download(repo, file, revision=rev, repo_type="dataset"))


def prepare():
    DIR.mkdir(exist_ok=True, parents=True)
    pool = []
    for name, (repo, rev, folder, _) in SOURCES.items():
        path = source(repo, rev, folder + "/validation-00000-of-00001.parquet")
        records = duckdb.read_parquet(str(path)).fetchall()
        random.Random(f"{SEED}:{name}").shuffle(records)
        for r in records:
            if name == "hellaswag":
                uid, _, _, _, stem, choices, group, _, _, answer = r
                uid = f"{group}-{uid}"
                gold = int(answer)
            else:
                uid, stem, opts, answer = r
                choices = opts["text"]
                group = uid
                if answer not in opts["label"]:
                    continue
                gold = opts["label"].index(answer)
            if len(choices) != 4 or gold not in range(4):
                continue
            q = {
                "type": "choice",
                "instructions": stem,
                "criteria": dict(zip("ABCD", choices)),
            }
            row = {
                "id": f"{name}-{uid}",
                "group": str(group),
                "domain": name,
                "questions": {"q": q},
                "expected": {"q": "ABCD"[gold]},
            }
            if eligible(row):
                pool.append(row)
    old = [
        r
        for f in [
            "phase3/rows",
            "phase4/rows",
            "phase5/rows",
            "phase9/rows",
            "phase10/rows",
            "phase11/rows",
            "phase12/rows",
            "phase13/rows",
            "phase15/items",
            "phase16/curve/fresh",
            "phase16/curve/extra/fresh",
            "phase7/targeted",
            "phase7/control",
            "phase7/dev",
        ]
        for r in read("work/" + f + ".jsonl")
    ]
    accept = screen(pool, old + panel())
    wanted = set().union(*(grams(r["questions"]["q"]["instructions"]) for r in pool))
    blocked = set()
    paths = [
        source(
            "kpiya/kas-4b-train-data",
            "0cf94fbe48aa246f3c264a1c8ad5a9a9d30e80c1",
            f + ".jsonl",
        )
        for f in ("train", "calibrate")
    ]
    for path in [*paths, ROOT / "source.jsonl"]:
        with path.open() as f:
            for line in f:
                blocked.update(wanted.intersection(grams(line.replace('\\"', '"'))))
    selected = []
    groups = set()
    for name, (_, _, _, n) in SOURCES.items():
        kept = []
        for row in pool:
            if row["domain"] != name or row["group"] in groups:
                continue
            stem = row["questions"]["q"]["instructions"]
            if grams(stem) & blocked or not accept(row):
                continue
            if name == "hellaswag":
                row["questions"]["q"]["instructions"] = (
                    "Which ending most plausibly completes this passage? " + stem
                )
            kept.append(row)
            groups.add(row["group"])
            if len(kept) == n:
                break
        print(name, len(kept), flush=True)
        assert len(kept) == n
        selected += kept
    random.Random(SEED).shuffle(selected)
    assert len({r["id"] for r in selected}) == 1000
    split = json.loads((DEST / "split.json").read_text())
    cal = read(OUT / "fresh.jsonl") + read(OUT / "extra/fresh.jsonl")
    mask = np.array([r["id"] in split["fit"] for r in cal])
    assert mask.sum() == 400
    g = np.array(["ABCD".index(r["expected"]["q"]) for r in cal])
    pred = np.array(
        [
            x
            for d in [OUT, OUT / "extra"]
            for x in json.loads((d / "v1.json").read_text())
        ]
    )
    t = {
        "v1": fit(pred[mask], g[mask]),
        "4008": json.loads((DEST / "temperature.json").read_text())["temperature"],
    }
    data = "".join(json.dumps(r) + "\n" for r in selected)
    spec = {
        "sources": SOURCES,
        "temperatures": t,
        "sha256": hashlib.sha256(data.encode()).hexdigest(),
        "seed": SEED,
    }
    path = DIR / "manifest.json"
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(spec))
    path.write_text(json.dumps(spec, indent=2))
    (DIR / "items.jsonl").write_text(data)
    print(spec, flush=True)


if __name__ == "__main__":
    prepare()


def evaluate(name, *, replay_adapter=None):
    import mlx.core as mx

    from experiments.phase16.calibrate import load_candidate

    spec = json.loads((DIR / "manifest.json").read_text())
    assert sha(DIR / "items.jsonl") == spec["sha256"]
    rows = read(DIR / "items.jsonl")
    adapter = None
    if replay_adapter is not None:
        assert name in {"early-3512", "early-5000"}
        adapter = replay_adapter
    elif name == "4008":
        adapter = source(REPO, REV, "early/4008/adapter_model.safetensors")
        assert (
            sha(adapter)
            == json.loads((DEST / "results.json").read_text())["adapter_sha256"]
        )
    else:
        assert name == "v1" and sha(V1 / "model.safetensors") == WEIGHT
    model, tok = load_candidate(name, adapter)
    model.eval()
    labels, codes = alphabet(tok)
    head = model.model.embed_tokens.weight[mx.array(codes[:4])]
    mx.eval(head)
    inputs = []
    for r in rows:
        q = r["questions"]["q"]
        payload, keys = build_payload(
            {}, "choice", q["instructions"], q["criteria"], labels
        )
        assert keys == list("ABCD")
        ids = tok.encode(
            render(tok, messages_for(payload, True)), add_special_tokens=False
        )
        assert len(ids) <= 4096
        inputs.append(ids)
    print(name, len(inputs), max(map(len, inputs)), flush=True)

    def predict(ids):
        x = mx.array([ids])
        mx.eval(x)
        start = time.perf_counter()
        logits = (model.model(x)[0, -1] @ head.T).astype(mx.float32).tolist()
        ms = 1000 * (time.perf_counter() - start)
        return logits, ms

    for ids in inputs[:8]:
        predict(ids)
    tmp = DIR / (name + ".tmp")
    with tmp.open("w") as f:
        for i, (row, ids) in enumerate(zip(rows, inputs, strict=True)):
            logits, ms = predict(ids)
            assert np.isfinite(logits).all() and ms > 0
            print(
                json.dumps(
                    {
                        "id": row["id"],
                        "logits": logits,
                        "ms": ms,
                        "tokens": len(ids),
                        "digest": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    }
                ),
                file=f,
                flush=True,
            )
            if i % 100 == 99:
                print(name, i + 1, flush=True)
    assert read(tmp)[0]["logits"] == predict(inputs[0])[0]
    tmp.replace(DIR / (name + ".jsonl"))
