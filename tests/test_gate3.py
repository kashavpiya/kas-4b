import json
import math
import random

from experiments.gate2.generators import generate_split
from experiments.gate3.core import (
    LAST_MAP_NOTE,
    build_eval_arms,
    build_train_messages,
    fit_temperature,
    is_shuffle_eligible,
    permute_row_for_exposure,
    softmax,
    summarize_predictions,
)
from kas_engine.prompts import REPEAT, alphabet


class FakeTok:
    chat_template = None
    all_special_ids = []

    def encode(self, text, **kwargs):
        if text == "BQ" or text.endswith("\nBQ"):
            return list(text)
        if text.isupper() and len(text) <= 2:
            return [text]
        if "\nAnswer:\n" in text:
            prefix, answer = text.rsplit("\nAnswer:\n", 1)
            return list(prefix + "\nAnswer:\n") + ([answer] if answer else [])
        return list(text)


def test_never_shuffles_ordered_or_binary():
    rows, _ = generate_split("dev", 140, seed=2512)
    rng = random.Random(42)
    for r in rows:
        q_name = next(iter(r["questions"]))
        q = r["questions"][q_name]
        if q["type"] == "noul":
            assert not is_shuffle_eligible(r)
        elif r["skill"] == "state_workflow" and q_name == "final_stage":
            assert not is_shuffle_eligible(r)
            _, keys, idx, gold = permute_row_for_exposure(r, rng, shuffle_choices=True)
            assert keys == list(q["criteria"]) and keys[idx] == gold
        else:
            assert is_shuffle_eligible(r)
            _, keys, idx, gold = permute_row_for_exposure(r, rng, shuffle_choices=True)
            assert set(keys) == set(q["criteria"]) and keys[idx] == gold


def test_eval_arms_and_keep_letters_parity():
    labels, _ = alphabet(FakeTok())
    rows, _ = generate_split("dev", 140, seed=2512)
    seen_255 = False
    for r in rows:
        arms = build_eval_arms(r, labels, seed=2512)
        if arms["eligible_rotate"]:
            assert arms["shift"] >= 1
            assert arms["lp_idx"] != arms["target_idx_q"]
            rot_first, rot_last = arms["rotated_lastmap"][-1]["content"].split(REPEAT)
            keep_first, keep_last = arms["keep_letters_lastmap"][-1]["content"].split(REPEAT)
            assert rot_last == keep_last
            rot_opts = json.loads(rot_first)["options"]
            keep_opts = json.loads(keep_first)["options"]
            last_opts = json.loads(keep_last.split("\n\nImportant:")[0])["options"]
            assert list(keep_opts.values()) == list(rot_opts.values())
            assert keep_opts == last_opts
            if arms["n_opts"] == 255:
                seen_255 = True
    assert seen_255


def test_temperature_scaling_improves_overconfident_nll_and_keeps_argmax():
    recs = [([6.0, 0.0, 0.0], 0)] * 5 + [([4.0, 0.0, 0.0], 1)] * 5
    fit = fit_temperature(recs)
    assert fit["temperature"] > 1.0
    assert fit["nll_after"] < fit["nll_before"]
    for logits, _ in recs:
        p1 = softmax(logits, 1.0)
        pt = softmax(logits, fit["temperature"])
        assert p1.index(max(p1)) == pt.index(max(pt))


def test_summarize_predictions_metrics():
    recs = [
        {
            "skill": "rare_positive", "n_opts": 2, "target_idx_q": 1,
            "once_raw": {"probs": [0.2, 0.8], "correct": True},
            "exact_lastmap": {"probs": [0.6, 0.4], "correct": False},
        },
        {
            "skill": "retrieval_catalog", "n_opts": 69, "target_idx_q": 0, "lp_idx": 1,
            "once_raw": {"probs": [0.7, 0.3], "correct": True},
            "exact_lastmap": {"probs": [0.8, 0.2], "correct": True},
            "rotated_lastmap": {"probs": [0.3, 0.7], "correct": False},
            "keep_letters_lastmap": {"probs": [0.7, 0.3], "correct": True},
        },
    ]
    s = summarize_predictions(recs)
    assert s["arms"]["once_raw"]["rare_positive"]["f1"] == 1.0
    assert s["arms"]["exact_lastmap"]["rare_positive"]["fn"] == 1
    assert s["arms"]["rotated_lastmap"]["retrieval_ge69"] == {"correct": 0, "n": 1}
    assert s["arms"]["rotated_lastmap"]["argmax_Lp"] == 1
    assert s["paired"]["rotated_lastmap_vs_exact_lastmap"] == {"n": 1, "fixes": 0, "harms": 1, "net": -1}


def test_build_train_messages_exact_vs_mixed_pq():
    labels, _ = alphabet(FakeTok())
    rows, _ = generate_split("train", 140, seed=2512)
    rng = random.Random(123)
    pq_seen = 0
    for r in rows:
        msgs_eq, tgt_eq, n_eq, used_pq_eq, _ = build_train_messages(r, labels, rng, "exact_qq")
        assert not used_pq_eq and LAST_MAP_NOTE in msgs_eq[-1]["content"]
        first_e, last_e = msgs_eq[-1]["content"].split(REPEAT)
        assert first_e + LAST_MAP_NOTE == last_e

        msgs_m, tgt_m, n_m, used_pq_m, _ = build_train_messages(r, labels, rng, "mixed_pq")
        assert tgt_m == tgt_eq and n_m == n_eq
        first_m, last_m = msgs_m[-1]["content"].split(REPEAT)
        assert last_m == last_e  # Final view Q is ALWAYS identical!
        if used_pq_m:
            assert is_shuffle_eligible(r)
            assert first_m != first_e
            pq_seen += 1
        else:
            assert first_m == first_e
    assert pq_seen > 10
