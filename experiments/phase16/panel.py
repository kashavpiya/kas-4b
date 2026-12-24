"""Freeze eight independent procedural development families before baseline scoring."""

import json
import random

from experiments.gate2.generators import prompt_fingerprint
from experiments.gate4.design import digest
from experiments.phase15.design import V1, WEIGHT, sha
from experiments.phase16.build import ROOT, SEED
from kas_engine.prompts import alphabet, build_payload, messages_for, render


def cases(rng):
    while True:
        a, b, c, d = rng.sample(range(5, 96), 4)
        p = [a, b, c, d]
        yield (
            "route",
            p,
            "Which stop has the shortest wait in minutes? Stops are numbered from 1.",
            [1, 2, 3, 4],
            p.index(min(p)) + 1,
        )
        yield "code", f"v = {p}", "In Python, what is v[::-1][1]?", p, c
        yield (
            "preference",
            {"prices": p, "budget": 50},
            "I want the highest price within my budget. If none qualify, choose skip.",
            p + ["skip"],
            max((x for x in p if x <= 50), default="skip"),
        )
        yield (
            "quantity",
            {"passengers": a + b, "seats": c},
            "How many identical buses are needed at minimum to carry everyone in one trip?",
            list(range(max(1, (a + b - 1) // c), max(1, (a + b - 1) // c) + 4)),
            (a + b - 1) // c + 1,
        )
        yield (
            "logic",
            {"edges": [[a, b], [b, c], [c, d]]},
            f"Following these directed edges from {a}, where are you after two steps?",
            p,
            c,
        )
        yield (
            "retrieval",
            dict(zip(map(str, p), p[1:] + p[:1])),
            f"Which key maps to the value {b}?",
            p,
            a,
        )
        yield (
            "calendar",
            {"start": a, "end": b, "visit": c},
            "Does the visit fall strictly between the two times, regardless of order?",
            ["yes", "no"],
            "yes" if min(a, b) < c < max(a, b) else "no",
        )
        action = rng.choice(["show", "delete", "explain what an invoice is", "send"])
        yield (
            "tools",
            {"intent": action, "invoice": a, "customer": b, "amount": c},
            "Show requests require lookup. Send requests require mail. Never call a tool for explanations or unsupported operations.",
            ["lookup", "mail", "no call"],
            {"show": "lookup", "send": "mail"}.get(action, "no call"),
        )


def panel():
    rng = random.Random(SEED + 1)
    seen = set()
    rows = []
    for domain, state, question, opts, gold in cases(rng):
        if domain == "quantity":
            opts = rng.sample([i for i in range(1, 40) if i != gold], 3) + [gold]
        rng.shuffle(opts)
        criteria = dict(zip("ABCDE", map(str, opts)))
        row = {
            "id": f"p16-dev-{len(rows)}",
            "domain": domain,
            "state": state,
            "questions": {
                "q": {"type": "choice", "instructions": question, "criteria": criteria}
            },
            "expected": {"q": "ABCDE"[opts.index(gold)]},
        }
        assert prompt_fingerprint(row) not in seen
        seen.add(prompt_fingerprint(row))
        rows.append(row)
        if len(rows) == 2688:
            return rows


if __name__ == "__main__":
    import mlx.core as mx
    from mlx_lm import load

    rows = panel()
    panel_hash = digest(rows)
    print("Panel", panel_hash, flush=True)
    assert sha(V1 / "model.safetensors") == WEIGHT
    model, tok = load(str(V1))
    labels, codes = alphabet(tok)
    head = model.model.embed_tokens.weight[mx.array(codes[:5])]
    dest = ROOT / "baseline.jsonl"
    with dest.with_suffix(".tmp").open("w") as f:
        for i, row in enumerate(rows):
            q = row["questions"]["q"]
            payload, keys = build_payload(
                row["state"], "choice", q["instructions"], q["criteria"], labels
            )
            ids = tok.encode(
                render(tok, messages_for(payload, True)), add_special_tokens=False
            )
            logits = model.model(mx.array([ids]))[0, -1] @ head[: len(keys)].T
            probs = mx.softmax(logits.astype(mx.float32)).tolist()
            assert abs(sum(probs) - 1) < 1e-5
            print(
                json.dumps([row["id"], keys.index(row["expected"]["q"]), probs]), file=f
            )
            if i % 200 == 199:
                print(i + 1, flush=True)
    dest.with_suffix(".tmp").replace(dest)
