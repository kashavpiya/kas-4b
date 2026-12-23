"""Evaluate frozen Kas v1 locally on work/gate2/dev.jsonl via MLX (locked_eval stays sealed!)."""
import argparse
import json
import time
from pathlib import Path

from experiments.gate3.core import build_eval_arms, fit_temperature, summarize_predictions
from kas_engine.prompts import alphabet, render


def main():
    import mlx.core as mx
    from mlx_lm import load

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="work/kas-4b")
    parser.add_argument("--dev", type=Path, default=Path("work/gate2/dev.jsonl"))
    parser.add_argument("--limit-tokens", type=int, default=3072)
    parser.add_argument("--max-items", type=int, default=0, help="0 = full split")
    parser.add_argument("--seed", type=int, default=2512)
    parser.add_argument("--out", type=Path, default=Path("work/gate2/kas_v1_dev_eval.jsonl"))
    parser.add_argument("--summary", type=Path, default=Path("experiments/gate2_kas_v1_dev_2026-12-23.json"))
    parser.add_argument("--shift", type=int)
    parser.add_argument("--factorial", action="store_true", help="Cross repetition with final-map instruction")
    args = parser.parse_args()

    # Safety guard: never accidentally open locked_eval in exploratory runs.
    assert "locked_eval" not in str(args.dev), "Keep locked_eval sealed!"

    rows = [json.loads(l) for l in args.dev.read_text().splitlines()]
    if args.max_items:
        rows = rows[:args.max_items]

    t0 = time.monotonic()
    model, tok = load(args.model)
    labels, codes = alphabet(tok)
    assert model.args.tie_word_embeddings
    all_head = model.model.embed_tokens.weight[mx.array(codes)]

    def score(msgs, n_opts):
        ids = tok.encode(render(tok, msgs), add_special_tokens=False)
        if len(ids) > args.limit_tokens:
            return None, len(ids)
        hidden = model.model(mx.array([ids]))[0, -1]
        logits = (hidden @ all_head[:n_opts].T).astype(mx.float32)
        probs = mx.softmax(logits).tolist()
        return {"tokens": len(ids), "logits": [round(x, 5) for x in logits.tolist()], "probs": [round(x, 6) for x in probs]}, len(ids)

    records = []
    skipped_over_limit = {"once_raw": 0, "exact_lastmap": 0, "rotated_lastmap": 0, "keep_letters_lastmap": 0}
    if args.factorial:
        skipped_over_limit = dict.fromkeys(("once_raw", "once_lastmap", "exact_raw", "exact_lastmap"), 0)
    with args.out.open("w") as f:
        for i, row in enumerate(rows, 1):
            arms = build_eval_arms(row, labels, seed=args.seed, shift_override=args.shift)
            rec = {
                "id": row["id"],
                "group_id": row["group_id"],
                "skill": row["skill"],
                "domain": row["domain"],
                "n_opts": arms["n_opts"],
                "target_idx_q": arms["target_idx_q"],
                "eligible_rotate": arms["eligible_rotate"],
            }
            if arms["eligible_rotate"]:
                rec["lp_idx"] = arms["lp_idx"]
            arm_list = ["once_raw", "exact_lastmap"]
            if arms["eligible_rotate"]:
                arm_list += ["rotated_lastmap", "keep_letters_lastmap"]
            if args.factorial:
                arm_list = list(skipped_over_limit)
            for arm_name in arm_list:
                res, n_tok = score(arms[arm_name], arms["n_opts"])
                if res is None:
                    skipped_over_limit[arm_name] += 1
                    continue
                pred = res["probs"].index(max(res["probs"]))
                res["correct"] = (pred == arms["target_idx_q"])
                rec[arm_name] = res
            records.append(rec)
            # Omit full 255-dim logit arrays on stdout/disk? Keep probs compact; drop logits for n_opts > 10.
            slim = dict(rec)
            for arm_name in arm_list:
                if arm_name in slim and slim["n_opts"] > 10:
                    slim[arm_name] = {k: v for k, v in slim[arm_name].items() if k != "logits"}
            print(json.dumps(slim), file=f, flush=True)
            if i % 50 == 0 or i == len(rows):
                dt = time.monotonic() - t0
                done_once = [r for r in records if "once_raw" in r]
                acc = sum(r["once_raw"]["correct"] for r in done_once) / max(1, len(done_once))
                print(f"[{i}/{len(rows)}] elapsed={dt:.1f}s once_acc={acc:.3f}", flush=True)

    summary = summarize_predictions(records, arm_names=tuple(skipped_over_limit))
    if args.factorial:
        from experiments.gate3.paired_pilot_bootstrap import _boot_diff
        complete = [{a: r[a]["correct"] for a in skipped_over_limit} for r in records
                    if all(a in r for a in skipped_over_limit)]
        summary["complete_n"] = len(complete)
        summary["paired_delta_ci95"] = {
            a+"-"+b: _boot_diff(complete, a, b) for a, b in (
                ("exact_raw", "once_raw"), ("exact_lastmap", "once_lastmap"),
                ("once_lastmap", "once_raw"), ("exact_lastmap", "exact_raw"))}
    summary["elapsed_seconds"] = round(time.monotonic() - t0, 2)
    summary["limit_tokens"] = args.limit_tokens
    summary["shift_override"] = args.shift
    summary["model"] = args.model
    summary["split"] = str(args.dev)
    summary["skipped_over_limit"] = skipped_over_limit
    summary["caveat"] = "Frozen model development diagnostic only. See split and model fields for provenance."
    # Temperature scaling fit on once_raw dev logits? NO — report diagnostic only (true T must be fit on cal!).
    args.summary.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== SUMMARY ===")
    for arm, st in summary["arms"].items():
        print(f"{arm:22s}: {st['correct']:3d}/{st['n']} ({100*st['acc']:5.1f}%) nll={st['nll']:.4f} brier={st['brier']:.4f} "
              f"P(Lq)={st['mean_p_Lq']} P(Lp)={st['mean_p_Lp']} #Lp={st['argmax_Lp']} "
              f"ret<=68={st['retrieval_le68']['correct']}/{st['retrieval_le68']['n']} "
              f"ret>=69={st['retrieval_ge69']['correct']}/{st['retrieval_ge69']['n']} "
              f"rp_f1={st['rare_positive']['f1']}")
    print("Paired:", json.dumps(summary["paired"], indent=2))
    print("Skipped over limit:", skipped_over_limit)


if __name__ == "__main__":
    main()
