"""Frozen evaluation cohorts and common training schedule for the local transfer pilot."""
import hashlib
import json
import random
from pathlib import Path

from experiments.gate2.generators import generate_split, prompt_fingerprint
from experiments.gate3.core import build_train_messages, is_shuffle_eligible
from kas_engine.prompts import render

ROOT = Path("work/gate4")
SEED = 2512
MODES = ("exact_qq", "mixed_pq")


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def digest(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=False, separators=(",", ":")).encode()).hexdigest()


def cohorts():
    cs = read("work/external/csqa.jsonl")
    assert len({x["group_id"] for x in cs[:400]}) == 400
    tools = []
    seen = set()
    for row in sorted(read("work/external/glaive.candidates.jsonl"), key=lambda r: r["id"]):
        name = row["group_id"]
        if name in seen or not is_shuffle_eligible(row):
            continue
        index = list(row["questions"]["tool"]["criteria"]).index(name)
        if index != len(tools) % 2:
            continue
        seen.add(name)
        tools.append(row)
        if len(tools) == 100:
            break
    assert len(tools) == 100
    groups = {"commonsense": cs[200:400], "tool_proxy": tools,
              "positions": read("work/gate2_v2/position_sweep.jsonl"),
              "stress": read("work/gate2_v2/boundary.jsonl")}
    rows = sum(groups.values(), [])
    assert len(rows) == len({r["id"] for r in rows}) == len({prompt_fingerprint(r) for r in rows}) == 610
    assert all(is_shuffle_eligible(r) for r in rows)
    return groups


def schedule(tokenizer, labels, train_seed=SEED):
    # Hold the previous synthetic training recipe fixed for this test.
    pool = generate_split("train", 2000, seed=SEED)[0][:320]
    def encode(messages):
        return tokenizer.encode(render(tokenizer, messages), add_special_tokens=False)
    fit = [r for r in pool if len(encode(build_train_messages(r, labels, random.Random(0))[0])) <= 1792]
    order = []
    for ep in range(2):
        copy = fit[:]
        random.Random(f"{SEED}:ep:{ep}").shuffle(copy)
        order.extend(copy)
    order = order[:len(order)//16*16]
    # Keep the exact Phase 1 multiset, including the incomplete final epoch.
    if train_seed != SEED:
        for start in range(0,len(order),len(fit)):
            chunk = order[start:start+len(fit)]
            random.Random(f"{train_seed}:order:{start}").shuffle(chunk)
            order[start:start+len(fit)] = chunk
    arms = {}
    for mode in MODES:
        rng = random.Random(f"{train_seed}:arm:{mode}")
        samples = []
        for row in order:
            msgs, y, n, mixed, _ = build_train_messages(row, labels, rng, mode)
            ids = encode(msgs)
            if len(ids) > 1792:
                raise ValueError("Unexpected training overflow")
            samples.append((ids, y, n, mixed))
        arms[mode] = samples
    for a, b in zip(*arms.values(), strict=True):
        assert (len(a[0]), a[1:3]) == (len(b[0]), b[1:3])
    return order, arms


def prepare(tok, labels, train_seed=SEED):
    groups = cohorts()
    order, arms = schedule(tok, labels, train_seed)
    assert {prompt_fingerprint(r) for r in order}.isdisjoint(
        prompt_fingerprint(r) for rows in groups.values() for r in rows)
    manifest = dict(cohorts={k: [len(v), digest(v)] for k,v in groups.items()},
                    train_order=digest(order), exposures=len(order), seed=train_seed,
                    tokens=sum(len(s[0]) for s in arms["exact_qq"]),
                    remapped=sum(s[-1] for s in arms["mixed_pq"]))
    return groups, arms, manifest


if __name__ == "__main__":
    from transformers import AutoTokenizer
    from kas_engine.prompts import alphabet
    tok = AutoTokenizer.from_pretrained("work/Qwen3-4B")
    print(prepare(tok, alphabet(tok)[0])[2])
