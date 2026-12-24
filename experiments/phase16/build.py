"""Build a private synthetic candidate pool from train-only families."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from experiments.gate2.generators import (
    GENERATORS,
    _meta,
    allocate_counts,
    prompt_fingerprint,
)
from experiments.gate3.core import build_train_messages, is_shuffle_eligible
from kas_engine.prompts import alphabet, render

ROOT = Path("work/phase16")
SEED = 1616


def extra(skill, n):
    rng = random.Random(f"{SEED}:{skill}")
    for i in range(n):
        a, b, c = rng.sample(range(2, 91), 3)
        if skill == "arithmetic_symbolic":
            state = {"boxes": a, "units_per_box": b, "loose": c}
            question = "How many units are there, including loose ones?"
            value = a * b + c
        elif skill == "code_execution":
            state = f"x = {a}\nfor j in range({b % 6 + 2}):\n    x = (x + {c} + j) % 97"
            question = "What is x after this Python code runs?"
            k = b % 6 + 2
            value = (a + k * c + k * (k - 1) // 2) % 97
        else:
            traits = rng.sample(
                [
                    "finish",
                    "weight",
                    "grip",
                    "comfort",
                    "durability",
                    "shape",
                    "texture",
                    "color",
                    "size",
                    "balance",
                    "insulation",
                    "padding",
                ],
                4,
            )
            terms = rng.sample(
                [
                    "great",
                    "superb",
                    "excellent",
                    "awful",
                    "poor",
                    "disappointing",
                    "mediocre",
                    "ordinary",
                    "average",
                ],
                3,
            )
            state = " ".join(f"The {x} was {y}." for x, y in zip(traits, terms))
            target = rng.choice(traits)
            question = f"Which opinion was expressed about the {target}?"
            value = dict(zip(traits, terms)).get(target, "Not mentioned")
        options = (
            [*terms, "Not mentioned"]
            if skill == "rare_positive"
            else [
                value,
                value + 1,
                abs(value - 2) if value > 1 else value + 3,
                value + 5,
            ]
        )
        rng.shuffle(options)
        group = f"p16-{skill}-{i}"
        yield {
            **_meta("train", skill, skill, group, group, "choice", 4, SEED),
            "generator": "phase16.extra",
            "revision": "phase16-v1",
            "source": "kas_phase16",
            "state": state,
            "questions": {
                "answer": {
                    "type": "choice",
                    "instructions": question,
                    "criteria": {str(x): str(x) for x in options},
                }
            },
            "expected": {"answer": str(value)},
        }


def pool():
    seen = {
        prompt_fingerprint(json.loads(line))
        for split in ("train", "dev", "cal")
        for line in Path(f"work/gate2/{split}.jsonl").read_text().splitlines()
    }
    rows = []
    rng = random.Random(SEED)
    for skill, quota in allocate_counts(50000).items():
        if skill in ("arithmetic_symbolic", "rare_positive", "code_execution"):
            source = extra(skill, quota * 2)
        else:
            kw = {"position_policy": "balanced"} if skill == "retrieval_catalog" else {}
            source = GENERATORS[skill](
                "train",
                quota * 3 if skill == "policy_entailment" else quota + 500,
                SEED,
                **kw,
            )
        count = 0
        for r in source:
            if skill == "policy_entailment" and r["q_type"] != "noul":
                continue  # Multiple rejection reasons can apply.
            fp = prompt_fingerprint(r)
            if fp in seen:
                continue
            seen.add(fp)
            if is_shuffle_eligible(r) and skill != "retrieval_catalog":
                q = next(iter(r["questions"].values()))
                items = list(q["criteria"].items())
                rng.shuffle(items)
                q["criteria"] = dict(items)
            rows.append(r)
            count += 1
            if count == quota:
                break
        assert count == quota, (skill, count)
    rng.shuffle(rows)
    assert len({r["id"] for r in rows}) == 50000
    assert set(
        Counter(r["group_id"] for r in rows if r["skill"] == "state_workflow").values()
    ) == {2}
    return rows


def main():
    from transformers import AutoTokenizer

    ROOT.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("work/gate4/base")
    labels, codes = alphabet(tok)
    rng = random.Random(SEED)
    rows = pool()
    print("Unique rows", len(rows), flush=True)
    counts = Counter()
    total = longest = 0
    with (ROOT / "source.tmp").open("w") as raw, (ROOT / "train.tmp").open("w") as out:
        for i, r in enumerate(rows):
            messages, y, n, _pq, _ = build_train_messages(r, labels, rng, "mixed_pq")
            text = render(tok, messages)
            ids = tok.encode(text, add_special_tokens=False)
            assert 0 <= y < n and tok.encode(
                text + labels[y], add_special_tokens=False
            ) == ids + [codes[y]]
            assert len(ids) <= 8192
            total += len(ids)
            longest = max(longest, len(ids))
            counts[r["skill"]] += 1
            print(json.dumps(r), file=raw)
            print(json.dumps([ids, y, n], separators=(",", ":")), file=out)
            if i % 5000 == 4999:
                print(i + 1, total, longest, flush=True)
    meta = {
        "seed": SEED,
        "counts": counts,
        "tokens": total,
        "longest": longest,
        "codes": codes,
    }
    for name in ("source", "train"):
        path = ROOT / (name + ".jsonl")
        (ROOT / (name + ".tmp")).replace(path)
        meta[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (ROOT / "manifest.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
