"""Disjoint development subjects for the Qwen3.5 instruction control."""
import json
from pathlib import Path

from experiments.gate4.design import digest, read
from experiments.phase3.prepare import candidates, eligible, screen

OUT = Path("work/phase4")
HERE = Path(__file__).parent
SUBJECTS = ("professional_psychology professional_accounting philosophy high_school_biology "
            "high_school_mathematics moral_disputes high_school_microeconomics human_aging "
            "high_school_chemistry high_school_government_and_politics world_religions "
            "high_school_statistics").split()


def main():
    previous = read("work/phase3/rows.jsonl")
    prior = json.loads(Path("experiments/phase3/manifest.json").read_text())
    assert digest(previous) == prior["rows_sha256"]
    assert not set(SUBJECTS).intersection(prior["subjects"])
    pool = sorted((r for r in candidates(SUBJECTS) if eligible(r)),key=lambda r:r["id"])
    accept = screen(pool, previous)
    selected = []
    for domain in SUBJECTS+["commonsense_qa"]:
        limit = 64 if domain=="commonsense_qa" else 16
        keep = []
        for row in pool:
            if row["domain"]==domain and accept(row):
                keep.append(row)
                if len(keep)==limit:
                    break
        assert len(keep)==limit, domain
        selected.extend(keep)
    ids = [r["id"] for r in selected]
    assert len(set(ids))==256 and not set(ids).intersection(prior["ids"])
    manifest = dict(ids=ids,subjects=SUBJECTS,rows_sha256=digest(selected),
                    sources={r["source"]:r["revision"] for r in selected})
    path = HERE/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise ValueError("Cohort changed")
    path.write_text(json.dumps(manifest,indent=2)+"\n")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected))


if __name__=="__main__":
    main()
