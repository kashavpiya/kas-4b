from collections import Counter

import pytest

from experiments.gate2.generators import GENERATORS, generate_split, prompt_fingerprint
from kas_engine.build_train_data import row_to_messages
from kas_engine.prompts import alphabet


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


def test_gate2_disjoint_splits_and_determinism():
    splits = {s: generate_split(s, 140, seed=2512)[0] for s in ("train", "dev", "cal", "locked_eval")}
    assert splits["train"] == generate_split("train", 140, seed=2512)[0]
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = splits[names[i]], splits[names[j]]
            assert {r["group_id"] for r in a}.isdisjoint({r["group_id"] for r in b})
            assert {prompt_fingerprint(r) for r in a}.isdisjoint({prompt_fingerprint(r) for r in b})


def test_gate2_zero_silent_drops_and_boundaries():
    labels, _ = alphabet(FakeTok())
    rows, _ = generate_split("train", 250, seed=2512)
    skipped = Counter()
    ret_sizes = set()
    for r in rows:
        emitted = row_to_messages(r, labels, skipped)
        assert len(emitted) == 1
        if r["skill"] == "retrieval_catalog":
            ret_sizes.add(r["option_count"])
    assert sum(skipped.values()) == 0
    for expected in (68, 69, 77, 128, 151, 255):
        assert expected in ret_sizes


def test_gate2_rare_positive_prevalence_kept_low_in_eval():
    eval_rows = GENERATORS["rare_positive"]("locked_eval", 200, seed=2512)
    pos = sum(1 for r in eval_rows if r["expected"]["is_positive"] is True)
    assert pos == 30


def test_gate2_all_generators_emit_valid_schema():
    labels, _ = alphabet(FakeTok())
    for skill, fn in GENERATORS.items():
        rows = fn("dev", 16, seed=2512)
        assert len(rows) == 16
        skipped = Counter()
        for r in rows:
            assert r["label_origin"] == "synthetic_executable"
            assert r["skill"] == skill
            assert len(row_to_messages(r, labels, skipped)) == 1
        assert sum(skipped.values()) == 0
