"""Pure-Python core logic for Gate 3 pilot training, shuffling, calibration, and evaluation.

Kept PyTorch-free so every permutation, safety rule, metric, temperature fit, and
manifest check can be unit-tested locally on Apple silicon before touching a GPU.
"""
import json
import math
import random
from collections import Counter

from kas_engine.prompts import REPEAT, SYSTEM, build_payload, messages_for

LAST_MAP_NOTE = (
    "\n\nImportant: use the last options map above to select your answer. "
    "Output only the option key from the last options map."
)


def is_shuffle_eligible(row):
    """Only unordered `choice` items may be shuffled.

    Never shuffle `noul` binary polarity or ordered `state_workflow` `final_stage` rubrics.
    """
    q_name = next(iter(row["questions"]))
    q = row["questions"][q_name]
    if q.get("type") != "choice":
        return False
    if row.get("skill") == "state_workflow" and q_name == "final_stage":
        return False
    crit = q.get("criteria") or {}
    if len(crit) < 2:
        return False
    # Guard against positional references like "both A and B".
    lower_text = " ".join(str(v).lower() for v in crit.values())
    if "both a and b" in lower_text or "all of the above" in lower_text or "none of the above" in lower_text:
        return False
    return True


def permute_row_for_exposure(row, rng, shuffle_choices=False):
    """Return `(criteria_dict, keys_order, target_idx, gold_key)` for one exposure."""
    q_name = next(iter(row["questions"]))
    q = row["questions"][q_name]
    q_type = q["type"]
    expected = row["expected"][q_name]
    if q_type == "noul":
        keys = ["false", "true"]
        target_idx = int(expected) if isinstance(expected, bool) else keys.index(str(expected).lower())
        return q.get("criteria") or {}, keys, target_idx, keys[target_idx]
    crit = q["criteria"]
    keys = list(crit)
    if shuffle_choices and is_shuffle_eligible(row):
        keys = list(keys)
        rng.shuffle(keys)
    new_crit = {k: crit[k] for k in keys}
    return new_crit, keys, keys.index(expected), expected


def build_eval_arms(row, labels, seed=2512, *, shift_override=None):
    """Build matched Gate 1 eval arms `(once_raw, exact_lastmap, rotated_lastmap, keep_letters_lastmap)`.

    Uses a deterministic seed per `row['id']` so every model/checkpoint sees identical `(P, Q)` pairs.
    Non-shuffle-eligible rows omit both rotation arms.
    """
    q_name = next(iter(row["questions"]))
    q = row["questions"][q_name]
    crit, keys_q, target_idx_q, gold_key = permute_row_for_exposure(row, random.Random(0), shuffle_choices=False)
    payload_q, mapped_keys = build_payload(row.get("state"), q["type"], q["instructions"], crit, labels)
    assert mapped_keys == keys_q
    q_json = json.dumps(payload_q, ensure_ascii=False)

    def wrap(body):
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": body + LAST_MAP_NOTE}]

    out = {
        "keys_q": keys_q,
        "target_idx_q": target_idx_q,
        "gold_key": gold_key,
        "n_opts": len(keys_q),
        "eligible_rotate": is_shuffle_eligible(row) and len(keys_q) >= 2,
        "once_raw": messages_for(payload_q, False),
        "once_lastmap": wrap(q_json),
        "exact_raw": messages_for(payload_q, True),
        "exact_lastmap": wrap(q_json + REPEAT + q_json),
    }
    if out["eligible_rotate"]:
        rng = random.Random(f"{seed}:eval:{row['id']}")
        # Derange / rotate options left by 1..n-1 so every option moves slot (independent of gold).
        shift = rng.randrange(1, len(keys_q)) if shift_override is None else shift_override
        if not 1 <= shift < len(keys_q):
            raise ValueError("Rotation must move every option")
        keys_p = keys_q[shift:] + keys_q[:shift]
        crit_p = {k: crit[k] for k in keys_p}
        payload_p, _ = build_payload(row.get("state"), q["type"], q["instructions"], crit_p, labels)
        p_json = json.dumps(payload_p, ensure_ascii=False)
        # Letter index where the gold answer sits inside P:
        lp_idx = keys_p.index(gold_key)
        # Build P_keep: display items in P's order while keeping Q's letters attached.
        desc_by_key = payload_q["options"]
        label_by_key = {k: labels[idx] for idx, k in enumerate(keys_q)}
        reordered_opts = {label_by_key[k]: desc_by_key[label_by_key[k]] for k in keys_p}
        payload_keep = dict(payload_q)
        payload_keep["options"] = reordered_opts
        keep_json = json.dumps(payload_keep, ensure_ascii=False)

        out["lp_idx"] = lp_idx
        out["shift"] = shift
        out["rotated_lastmap"] = wrap(p_json + REPEAT + q_json)
        out["keep_letters_lastmap"] = wrap(keep_json + REPEAT + q_json)
    return out


def softmax(logits, temperature=1.0):
    t = max(float(temperature), 1e-6)
    scaled = [x / t for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    return [e / s for e in exps]


def fit_temperature(records, t_min=0.25, t_max=5.0, steps=60):
    """Fit global scalar temperature T minimizing NLL on a calibration split (golden-section search)."""
    def nll(temp):
        total = 0.0
        for logits, target in records:
            p = softmax(logits, temp)
            total -= math.log(max(p[target], 1e-12))
        return total / len(records)

    phi = (math.sqrt(5) - 1) / 2
    a, b = t_min, t_max
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(steps):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = nll(d)
    best_t = 0.5 * (a + b)
    return {
        "temperature": round(best_t, 4),
        "nll_before": round(nll(1.0), 4),
        "nll_after": round(nll(best_t), 4),
        "n": len(records),
    }


def summarize_predictions(records, arm_names=("once_raw", "exact_lastmap", "rotated_lastmap", "keep_letters_lastmap")):
    """Compute overall, per-skill, boundary (<=68 vs >=69), rare-positive F1, and leakage metrics."""
    summary = {}
    for arm in arm_names:
        sub = [r for r in records if arm in r]
        if not sub:
            continue
        n = len(sub)
        hits = 0
        nll = 0.0
        brier = 0.0
        by_skill = {}
        ret_le68 = [0, 0]
        ret_ge69 = [0, 0]
        rp_tp = rp_fp = rp_fn = 0
        pq_vals, pp_vals = [], []
        lp_hits = 0
        for r in sub:
            item = r[arm]
            p = item["probs"]
            g = r["target_idx_q"]
            pred = p.index(max(p))
            ok = int(pred == g)
            hits += ok
            nll -= math.log(max(p[g], 1e-12))
            brier += sum((p[i] - (1.0 if i == g else 0.0)) ** 2 for i in range(len(p)))
            sk = r["skill"]
            by_skill.setdefault(sk, [0, 0])
            by_skill[sk][0] += ok
            by_skill[sk][1] += 1
            if sk == "retrieval_catalog":
                bucket = ret_le68 if r["n_opts"] <= 68 else ret_ge69
                bucket[0] += ok
                bucket[1] += 1
            if sk == "rare_positive":
                if pred == 1 and g == 1:
                    rp_tp += 1
                elif pred == 1 and g == 0:
                    rp_fp += 1
                elif pred == 0 and g == 1:
                    rp_fn += 1
            if "lp_idx" in r:
                pq_vals.append(p[g])
                pp_vals.append(p[r["lp_idx"]])
                lp_hits += int(pred == r["lp_idx"])
        prec = rp_tp / (rp_tp + rp_fp) if (rp_tp + rp_fp) else 0.0
        rec = rp_tp / (rp_tp + rp_fn) if (rp_tp + rp_fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        summary[arm] = {
            "n": n,
            "correct": hits,
            "acc": round(hits / n, 4),
            "nll": round(nll / n, 4),
            "brier": round(brier / n, 4),
            "mean_p_Lq": round(sum(pq_vals) / len(pq_vals), 4) if pq_vals else None,
            "mean_p_Lp": round(sum(pp_vals) / len(pp_vals), 4) if pp_vals else None,
            "argmax_Lp": lp_hits if pq_vals else None,
            "by_skill": {k: {"correct": v[0], "n": v[1], "acc": round(v[0] / v[1], 4)} for k, v in sorted(by_skill.items())},
            "retrieval_le68": {"correct": ret_le68[0], "n": ret_le68[1]},
            "retrieval_ge69": {"correct": ret_ge69[0], "n": ret_ge69[1]},
            "rare_positive": {"tp": rp_tp, "fp": rp_fp, "fn": rp_fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)},
        }
    paired = {}
    for a, b in [
        ("rotated_lastmap", "exact_lastmap"),
        ("keep_letters_lastmap", "exact_lastmap"),
        ("rotated_lastmap", "keep_letters_lastmap"),
        ("exact_lastmap", "once_raw"),
    ]:
        both = [r for r in records if a in r and b in r]
        if not both:
            continue
        fix = sum(r[a]["correct"] and not r[b]["correct"] for r in both)
        harm = sum(not r[a]["correct"] and r[b]["correct"] for r in both)
        paired[f"{a}_vs_{b}"] = {"n": len(both), "fixes": fix, "harms": harm, "net": fix - harm}
    return {"arms": summary, "paired": paired}


def build_train_messages(row, labels, rng, repeat_mode="exact_qq"):
    """Build `(messages, target_idx, n_opts, used_pq)` for Gate 3 `exact_qq` vs `mixed_pq` training.

    Always uses the explicit `LAST_MAP_NOTE` and always sets `target_idx` from the final view `Q`.
    Never rotates `noul` binary items or ordered `state_workflow` `final_stage` rubrics.
    """
    assert repeat_mode in ("exact_qq", "mixed_pq")
    q_name = next(iter(row["questions"]))
    q = row["questions"][q_name]
    crit, keys_q, target_idx_q, _ = permute_row_for_exposure(row, rng, shuffle_choices=False)
    payload_q, mapped = build_payload(row.get("state"), q["type"], q["instructions"], crit, labels)
    assert mapped == keys_q
    q_json = json.dumps(payload_q, ensure_ascii=False)

    use_pq = (repeat_mode == "mixed_pq") and is_shuffle_eligible(row) and (rng.random() < 0.5)
    if use_pq:
        shift = rng.randrange(1, len(keys_q))
        keys_p = keys_q[shift:] + keys_q[:shift]
        crit_p = {k: crit[k] for k in keys_p}
        payload_p, _ = build_payload(row.get("state"), q["type"], q["instructions"], crit_p, labels)
        first_json = json.dumps(payload_p, ensure_ascii=False)
    else:
        first_json = q_json

    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": first_json + REPEAT + q_json + LAST_MAP_NOTE},
    ]
    return msgs, target_idx_q, len(keys_q), use_pq, payload_q
