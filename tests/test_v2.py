import json
from collections import Counter
from pathlib import Path

import pytest

from decision_index.engines.base import Unsupported
from kas_engine.build_train_data import row_to_messages
from kas_engine.engine import KasEngine
from kas_engine.prompts import REPEAT, alphabet, render


class FakeTokenizer:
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


def engine(tok):
    obj = KasEngine.__new__(KasEngine)
    obj.tok = tok
    obj._labels, obj._label_tok_ids = alphabet(tok)
    obj.limit = 100000
    obj.repeat_prompt = True
    return obj


@pytest.fixture(scope="module", params=["fake", "kas-4b", "Qwen3-4B", "Qwen3.5-4B"])
def scorer(request):
    if request.param == "fake":
        return engine(FakeTokenizer())
    path = Path("work") / request.param
    if not (path / "tokenizer.json").exists():
        pytest.skip("Tokenizer not staged")
    from transformers import AutoTokenizer
    return engine(AutoTokenizer.from_pretrained(path, local_files_only=True))


@pytest.mark.parametrize("n", [2, 4, 10, 68, 69, 77, 128, 151, 255])
def test_boundary(scorer, n):
    q = dict(type="choice", instructions="Pick", criteria={f"id{i}": None for i in range(n)})
    row = dict(state="東京", questions={"q": q}, expected={"q": f"id{n-1}"})
    [(messages, label, _, count)] = row_to_messages(row, scorer._labels, Counter())
    assert count == n and scorer._labels[68] == "BR"
    ids, keys, repeated = scorer._tokenize(row["state"], q)
    assert repeated and keys[-1] == row["expected"]["q"]
    assert scorer.tok.encode(render(scorer.tok, messages[:-1]) + label,
                             add_special_tokens=False) == ids + [scorer._label_tok_ids[n-1]]


@pytest.mark.parametrize("target,label", [(True, "B"), (False, "A"), ("false", "A"), ("true", "B")])
def test_binary(target, label):
    q = dict(type="noul", criteria={"true": "unsupported", "false": "grounded"})
    row = dict(questions={"q": q}, expected={"q": target})
    [(msgs, answer, _, n)] = row_to_messages(row, ["A", "B"], Counter())
    assert (answer, n) == (label, 2)
    assert json.loads(msgs[1]["content"].split(REPEAT)[0])["options"] == {
        "A": "grounded", "B": "unsupported"}


def test_fallback_and_rejection():
    obj = engine(FakeTokenizer())
    q = dict(type="noul")
    obj.repeat_prompt = False
    once = obj._tokenize(None, q)
    obj.repeat_prompt = True
    obj.limit = len(once[0])
    assert obj._tokenize(None, q) == once
    obj.limit -= 1
    with pytest.raises(Unsupported):
        obj._tokenize(None, q)


def test_reasons():
    skipped = Counter()
    row = dict(questions={"a": dict(type="noul"), "b": dict(type="choice"),
                          "c": dict(type="score"), "d": dict(type="choice")},
               expected={"a": "bad", "c": 1, "d": "missing"})
    assert not row_to_messages(row, ["A", "B"], skipped)
    assert skipped == dict(invalid_target=1, missing_target=1, unsupported_type=1,
                           invalid_option_count=1)


def test_rotated_view_only_changes_first_map(tmp_path):
    from experiments.repeat import examples
    row = dict(uuid="one", source_id="source", question="choose", tools=["{}", "{}"],
               answers={"direct": "alpha", "tool_call": "beta", "cannot_answer": "gamma",
                        "request_for_info": "delta"}, correct_answer="tool_call")
    path = tmp_path / "input"
    path.write_text(json.dumps(row))
    [(uid, order, gold, views)] = examples(path, set(), 1)
    single, exact, rotated = [x[-1]["content"] for x in views]
    assert exact == single + REPEAT + single
    first, last = rotated.split(REPEAT)
    assert last == single
    assert list(json.loads(first)["options"].values()) == [
        row["answers"][k] for k in order[1:] + order[:1]]
    assert json.loads(last)["options"]["ABCD"[order.index(gold)]] == "beta"
    with pytest.raises(ValueError, match="Insufficient"):
        list(examples(path, {uid}, 1))


def test_fixtures_have_disjoint_families_and_valid_actions():
    from experiments.tool_fixtures import generate
    train, dev = generate("train"), generate("dev")
    assert train == generate("train")
    def tools(rows):
        return {t["name"] for r in rows for t in r["state"]["tools"]}
    assert tools(train).isdisjoint(tools(dev))
    assert len({r["id"] for r in train + dev}) == len(train + dev)
    for r in train + dev:
        writes = [t for t in r["state"]["tools"] if not t["read_only"]]
        if not writes:
            target = "decline"
        else:
            missing = set(writes[0]["requires"]) - r["state"]["supplied"].keys()
            target = "ask" if missing else "call"
        [(msgs, answer, _, count)] = row_to_messages(r, list("ABCD"), Counter())
        assert count == 4
        assert list(r["questions"]["action"]["criteria"])["ABCD".index(answer)] == target


def test_keep_letters_control_preserves_mapping(tmp_path):
    from experiments.repeat import examples
    from experiments.repeat_controls import control_views
    row = dict(uuid="one", source_id="source", question="choose", tools=["{}", "{}"],
               answers={"direct": "alpha", "tool_call": "beta", "cannot_answer": "gamma",
                        "request_for_info": "delta"}, correct_answer="tool_call")
    path = tmp_path / "input"
    path.write_text(json.dumps(row))
    [(uid, order, gold, views)] = examples(path, set(), 1)
    ctrl = control_views(*views)
    rot_first, rot_last = ctrl["rotated_lastmap"][-1]["content"].split(REPEAT)
    keep_first, keep_last = ctrl["keep_letters_lastmap"][-1]["content"].split(REPEAT)
    assert rot_last == keep_last
    rot_opts = json.loads(rot_first)["options"]
    keep_opts = json.loads(keep_first)["options"]
    last_opts = json.loads(keep_last.split("\n\nImportant:")[0])["options"]
    # Display line order matches rotated P; letter->meaning matches final Q.
    assert list(keep_opts.values()) == list(rot_opts.values())
    assert keep_opts == last_opts
    assert list(keep_opts.keys()) != list(last_opts.keys())
