"""Evaluation only. Never merge these rows into training or the sealed split."""
import hashlib
import json
from pathlib import Path

from experiments.gate3.core import is_shuffle_eligible

REV = "94630fe30dad47192a8546eb75f094926d47e155"
SHA = "bdbd9bf9cc4d2349b24901038b2ab2f58e10e4e507ad2fd425dca55cd3cb6660"


def convert(row):
    choices = dict(zip(row["choices"]["label"], row["choices"]["text"], strict=True))
    if len(choices) != 5 or len(set(choices.values())) != 5 or row["answerKey"] not in choices:
        raise ValueError("Invalid five-choice validation item")
    return dict(id="csqa-" + row["id"], group_id=row["question_concept"],
                domain="commonsense_qa", skill="commonsense", split="external_dev",
                source="tau/commonsense_qa", revision=REV, upstream_split="validation",
                upstream_rights="MIT (dataset card)", label_origin="source_key",
                state={}, option_count=5, q_type="choice",
                questions={"q": dict(type="choice", instructions=row["question"], criteria=choices)},
                expected={"q": row["answerKey"]})


def main():
    import duckdb
    path = Path("work/external/csqa.parquet")
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected CommonsenseQA revision")
    data = duckdb.read_parquet(str(path))
    rows = [convert(dict(zip(data.columns, values))) for values in data.fetchall()
            if len(set(values[data.columns.index("choices")]["text"])) == 5]
    rows.sort(key=lambda row: hashlib.sha256(row["id"].encode()).digest())
    groups = set()
    with path.with_suffix(".jsonl").open("w") as f:
        for row in rows:
            if row["group_id"] in groups or not is_shuffle_eligible(row):
                continue
            groups.add(row["group_id"])
            print(json.dumps(row), file=f)
    print(len(rows), len(groups))


if __name__ == "__main__":
    main()
