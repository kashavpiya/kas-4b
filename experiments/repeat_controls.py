"""Gate 1 local MLX controls on the exact same 48 cases as experiments/repeat.py.

Compares:
- exact_lastmap (B): Q -> Q with explicit final-map instruction
- rotated_lastmap (C): P -> Q (rotated & reassigned letters) with explicit final-map instruction
- keep_letters_lastmap (C_pos): P_keep -> Q (rotated display order, Q's letters kept attached)
- indep_avg (D): independent single-pass forwards on P and Q, probabilities averaged after un-permuting
"""
import argparse
import json
import math
from pathlib import Path

from experiments.repeat import QUESTION, examples
from kas_engine.prompts import REPEAT, SYSTEM, build_payload, messages_for, render

LAST_MAP_NOTE = (
    "\n\nImportant: use the last options map above to select your answer. "
    "Output only the option key from the last options map."
)


def make_keep_letters_first(first_payload, final_payload):
    """Reorder display lines to match `first_payload` while keeping letters from `final_payload`."""
    desc_to_letter = {v: k for k, v in final_payload["options"].items()}
    assert len(desc_to_letter) == len(final_payload["options"]), "Duplicate option text"
    reordered = {desc_to_letter[v]: v for v in first_payload["options"].values()}
    result = dict(final_payload)
    result["options"] = reordered
    return result


def control_views(single_msgs, exact_msgs, rotated_msgs):
    """Build exact_lastmap, rotated_lastmap, keep_letters_lastmap, and indep_p messages."""
    first_str, final_str = rotated_msgs[-1]["content"].split(REPEAT)
    assert exact_msgs[-1]["content"] == final_str + REPEAT + final_str
    first_payload = json.loads(first_str)
    final_payload = json.loads(final_str)
    keep_payload = make_keep_letters_first(first_payload, final_payload)
    keep_str = json.dumps(keep_payload, ensure_ascii=False)

    def wrap(body):
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body + LAST_MAP_NOTE}]

    return {
        "exact_lastmap": wrap(final_str + REPEAT + final_str),
        "rotated_lastmap": wrap(first_str + REPEAT + final_str),
        "keep_letters_lastmap": wrap(keep_str + REPEAT + final_str),
        "indep_p": messages_for(first_payload, False),
    }


def summarize(records):
    n = len(records)
    arms = ["once_raw", "exact_raw", "rotated_raw",
            "exact_lastmap", "rotated_lastmap", "keep_letters_lastmap", "indep_avg"]
    print(f"n = {n}")
    print(f"{'arm':22s} {'acc':>10s} {'tok':>8s} {'nll':>8s} {'brier':>8s} {'P(L_q)':>8s} {'P(L_p)':>8s} {'#L_p':>5s}")
    for arm in arms:
        if arm not in records[0]:
            continue
        hits = sum(r[arm]["choice"] == r["gold"] for r in records)
        toks = sum(r[arm]["tokens"] for r in records)
        nll, brier, pq, pp, lp_hits = 0.0, 0.0, 0.0, 0.0, 0
        for r in records:
            g = r["order"].index(r["gold"])
            lp = (g - 1) % 4
            p = r[arm]["probs"]
            nll -= math.log(max(p[g], 1e-12))
            brier += sum((p[i] - (1.0 if i == g else 0.0)) ** 2 for i in range(4))
            pq += p[g]
            pp += p[lp]
            lp_hits += int(p.index(max(p)) == lp)
        print(f"{arm:22s} {hits:2d}/{n} ({100*hits/n:4.1f}%) {toks:7d} "
              f"{nll/n:8.4f} {brier/n:8.4f} {pq/n:8.4f} {pp/n:8.4f} {lp_hits:5d}")

    print("\nPaired comparisons (fixes / harms):")
    for a, b in [
        ("rotated_raw", "exact_raw"),
        ("exact_lastmap", "exact_raw"),
        ("rotated_lastmap", "exact_lastmap"),
        ("keep_letters_lastmap", "exact_lastmap"),
        ("rotated_lastmap", "keep_letters_lastmap"),
        ("indep_avg", "once_raw"),
        ("indep_avg", "exact_lastmap"),
    ]:
        if a not in records[0] or b not in records[0]:
            continue
        fix = sum(r[a]["choice"] == r["gold"] and r[b]["choice"] != r["gold"] for r in records)
        harm = sum(r[a]["choice"] != r["gold"] and r[b]["choice"] == r["gold"] for r in records)
        print(f"  {a} vs {b}: +{fix} / -{harm} (net {fix - harm:+d})")


def main():
    import mlx.core as mx
    from mlx_lm import load
    from kas_engine.prompts import alphabet

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="work/kas-4b")
    parser.add_argument("--data", type=Path, default=Path("work/mcq.jsonl"))
    parser.add_argument("--exclude", default=Path("experiments/previous_pilot.txt"), type=Path)
    parser.add_argument("--baseline", default=Path("work/repeat.jsonl"), type=Path)
    parser.add_argument("--out", default=Path("work/repeat_controls.jsonl"), type=Path)
    parser.add_argument("--count", type=int, default=48)
    args = parser.parse_args()

    baseline_by_uid = {
        r["uuid"]: r for r in (json.loads(l) for l in args.baseline.read_text().splitlines())
    }
    excluded = set(args.exclude.read_text().splitlines())
    model, tok = load(args.model)
    labels, codes = alphabet(tok)
    assert labels[:4] == list("ABCD") and model.args.tie_word_embeddings
    head = model.model.embed_tokens.weight[mx.array(codes[:4])]

    def score(msgs):
        ids = tok.encode(render(tok, msgs), add_special_tokens=False)
        hidden = model.model(mx.array([ids]))[0, -1]
        probs = mx.softmax((hidden @ head.T).astype(mx.float32)).tolist()
        return len(ids), probs

    records = []
    with args.out.open("w") as f:
        for i, (uid, order, gold, views) in enumerate(examples(args.data, excluded, args.count), 1):
            base = baseline_by_uid[uid]
            assert base["order"] == order and base["gold"] == gold, f"Mismatch on {uid}"
            ctrl = control_views(*views)
            rec = {
                "uuid": uid,
                "order": order,
                "gold": gold,
                "once_raw": base["once"],
                "exact_raw": base["exact"],
                "rotated_raw": base["rotated"],
            }
            for name in ("exact_lastmap", "rotated_lastmap", "keep_letters_lastmap"):
                n_tok, probs = score(ctrl[name])
                rec[name] = dict(tokens=n_tok, probs=probs, choice=order[probs.index(max(probs))])

            # Independent P forward, un-permuted back to `order` (P rotates left by 1: first[i] = order[(i+1)%4]).
            p_tok, p_probs = score(ctrl["indep_p"])
            unperm_p = [p_probs[(k - 1) % 4] for k in range(4)]
            avg_probs = [0.5 * (base["once"]["probs"][k] + unperm_p[k]) for k in range(4)]
            rec["indep_p"] = dict(tokens=p_tok, probs=unperm_p, choice=order[unperm_p.index(max(unperm_p))])
            rec["indep_avg"] = dict(
                tokens=base["once"]["tokens"] + p_tok,
                probs=avg_probs,
                choice=order[avg_probs.index(max(avg_probs))],
            )
            records.append(rec)
            print(json.dumps(rec), file=f, flush=True)
            if i % 8 == 0:
                hits = {
                    k: sum(r[k]["choice"] == r["gold"] for r in records)
                    for k in ("exact_lastmap", "rotated_lastmap", "keep_letters_lastmap", "indep_avg")
                }
                print(i, hits, flush=True)

    print("\n=== SUMMARY ===")
    summarize(records)


if __name__ == "__main__":
    main()
