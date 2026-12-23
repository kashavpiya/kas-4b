"""Local MLX development comparison. Keep original tool order in every arm."""
import argparse
import json
import random
from pathlib import Path

from kas_engine.prompts import build_payload, messages_for, render

QUESTION = "Which response should the assistant give to the user's question, given the available tools?"


def examples(path, excluded, count):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    seen = {r["source_id"] for r in rows if r["uuid"] in excluded}
    rng = random.Random(2512)
    rng.shuffle(rows)
    for r in rows:
        if r["source_id"] in seen or len(r["tools"]) < 2:
            continue
        if len(str(r["tools"])) + len(str(r["answers"])) >= 2300:
            continue
        seen.add(r["source_id"])
        order = list(r["answers"])
        rng.shuffle(order)
        first = order[1:] + order[:1]
        state = {"tools": [json.loads(t) for t in r["tools"]], "question": r["question"]}
        def payload(keys):
            return build_payload(state, "choice", QUESTION,
                                 {k: r["answers"][k] for k in keys}, "ABCD")[0]
        final = payload(order)
        views = [messages_for(final, False), messages_for(final),
                 messages_for(final, True, payload(first))]
        yield r["uuid"], order, r["correct_answer"], views
        count -= 1
        if not count:
            return
    raise ValueError("Insufficient unique source IDs")


def main():
    import mlx.core as mx
    from mlx_lm import load
    from kas_engine.prompts import alphabet

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="work/kas-4b")
    parser.add_argument("--data", type=Path, default=Path("work/mcq.jsonl"))
    parser.add_argument("--exclude", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("work/repeat.jsonl"))
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()
    excluded = set(args.exclude.read_text().splitlines())
    model, tok = load(args.model)
    labels, codes = alphabet(tok)
    assert labels[:4] == list("ABCD") and model.args.tie_word_embeddings
    head = model.model.embed_tokens.weight[mx.array(codes[:4])]
    hits = [0, 0, 0]
    with args.out.open("x") as f:
        for i, (uid, order, gold, views) in enumerate(examples(args.data, excluded, args.count), 1):
            record = dict(uuid=uid, order=order, gold=gold)
            for j, (name, view) in enumerate(zip(["once", "exact", "rotated"], views)):
                ids = tok.encode(render(tok, view), add_special_tokens=False)
                hidden = model.model(mx.array([ids]))[0, -1]
                probs = mx.softmax((hidden @ head.T).astype(mx.float32)).tolist()
                choice = order[probs.index(max(probs))]
                hits[j] += int(choice == gold)
                record[name] = dict(tokens=len(ids), probs=probs, choice=choice)
            print(json.dumps(record), file=f, flush=True)
            if i % 8 == 0:
                print(i, hits, flush=True)


if __name__ == "__main__":
    main()
