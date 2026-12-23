"""Run from repository root. Only the validation split is used."""
import hashlib
import json
import re
from pathlib import Path

from experiments.gate4.design import read, digest, cohorts
from experiments.gate3.core import is_shuffle_eligible

OUT = Path("work/phase3")
REV = "c30699e8356da336a370243923dbaf21066bb9fe"
SUBJECTS = ("high_school_psychology high_school_macroeconomics nutrition "
            "conceptual_physics high_school_geography elementary_mathematics "
            "prehistory marketing").split()


def tokens(text):
    return re.findall(r"\w+", text.casefold())


def grams(text):
    words = tokens(text)
    return {" ".join(words[i:i+6]) for i in range(len(words)-5)}


def eligible(row):
    q = row["questions"]["q"]
    choices = list(q["criteria"].values())
    return (is_shuffle_eligible(row) and row["expected"]["q"] in q["criteria"]
            and len(set(tuple(tokens(c)) for c in choices)) == len(choices)
            and all(c.strip() for c in choices)
            and not re.search(r"\b(above|below|both [a-d] and|neither [a-d] nor|options? [a-d]\b|choices? [a-d]\b)", " ".join(choices), re.I)
            and len(tokens(q["instructions"])) >= 6
            and len(json.dumps(q)) < 1700)


def candidates(subjects=SUBJECTS):
    import duckdb
    for text, subject, choices, answer in duckdb.sql(
            "select question, subject, choices, answer from 'work/phase3/dev.parquet'").fetchall():
        if subject not in subjects or answer not in range(4) or len(choices) != 4:
            continue
        key = hashlib.sha256(text.encode()).hexdigest()
        yield dict(id="mmlu-"+key, group_id=key, domain=subject, state={},
                   source="cais/mmlu", revision=REV, upstream_split="validation",
                   split="external_dev", label_origin="source_key", skill=subject,
                   questions={"q": dict(type="choice", instructions=text,
                                        criteria=dict(zip("ABCD", choices)))},
                   expected={"q": "ABCD"[answer]})
    yield from read("work/external/csqa.jsonl")[400:]


def screen(pool, previous=()):
    def stem(r):
        return r["questions"]["q"]["instructions"]
    available = set().union(*(grams(stem(r)) for r in pool))
    blocked = set()
    paths = [Path("work/mcq.jsonl"), Path("work/external/glaive.candidates.jsonl")]
    paths += [Path(f"work/gate2/{split}.jsonl") for split in ("train","dev","cal")]
    paths += list(Path("work/decision-index-main/decision_index/data").rglob("*.json"))
    for path in paths:
        with path.open() as f:
            for line in f:
                blocked.update(available.intersection(grams(line)))
    old = read("work/external/csqa.jsonl")[:400] + sum(cohorts().values(), [])
    for row in old + list(previous):
        blocked.update(grams(json.dumps(row, ensure_ascii=False)))
    def accept(row):
        phrases = grams(stem(row))
        if not phrases or blocked & phrases:
            return False
        blocked.update(phrases)
        return True
    return accept


def main():
    pool = [r for r in candidates() if eligible(r)]
    accept = screen(pool)
    selected = []
    for subject in SUBJECTS + ["commonsense_qa"]:
        keep = []
        for row in sorted(pool, key=lambda r:r["id"]):
            if row["domain"] != subject or not accept(row):
                continue
            keep.append(row)
            if len(keep) == 16:
                break
        print(subject,len(keep))
        assert len(keep)==16
        selected.extend(keep)
    assert len({r["id"] for r in selected})==144
    manifest = dict(rows_sha256=digest(selected), subjects=SUBJECTS, per_subject=16,
                    sources={r["source"]:r["revision"] for r in selected},
                    parquet_sha256=hashlib.sha256((OUT/"dev.parquet").read_bytes()).hexdigest(),
                    ids=[r["id"] for r in selected])
    path = Path("experiments/phase3/manifest.json")
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Frozen cohort changed")
    path.write_text(json.dumps(manifest,indent=2)+"\n")
    (OUT/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected))


if __name__ == "__main__":
    main()
