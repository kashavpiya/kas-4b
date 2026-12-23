"""Freeze a first-pass margin cutoff and an unused development cohort."""
import json
from pathlib import Path
import numpy as np

from experiments.gate4.design import digest, read
from experiments.phase3.prepare import candidates, eligible, screen
from experiments.phase3.report import SEEDS

HERE = Path(__file__).parent
OUT = Path("work/phase5")
SUBJECTS = ("sociology astronomy high_school_physics electrical_engineering "
            "international_law logical_fallacies college_biology public_relations "
            "business_ethics college_medicine clinical_knowledge security_studies").split()


def margin(probs):
    ordered = sorted(probs)
    return ordered[-1]-ordered[-2]


def main():
    previous = []
    for phase in ("phase3","phase4"):
        rows = read(f"work/{phase}/rows.jsonl")
        manifest = json.loads((HERE.parent/phase/"manifest.json").read_text())
        assert digest(rows)==manifest["rows_sha256"]
        assert not set(SUBJECTS).intersection(manifest["subjects"])
        previous.extend(rows)
    margins = []
    for seed in SEEDS:
        preds = read(f"work/phase4/q35-{seed}-mixed_pq.jsonl")
        assert [p["id"] for p in preds]==manifest["ids"]
        margins.extend(margin(p["once_lastmap"]["probs"]) for p in preds[:192])
    threshold = float(np.quantile(margins,0.20))
    pool = sorted((r for r in candidates(SUBJECTS) if eligible(r)),key=lambda r:r["id"])
    accept = screen(pool,previous)
    selected = []
    for domain in SUBJECTS+["commonsense_qa"]:
        count = 64 if domain=="commonsense_qa" else 10
        kept = []
        for row in pool:
            if row["domain"]==domain and accept(row):
                kept.append(row)
                if len(kept)==count:
                    break
        assert len(kept)==count, (domain,len(kept))
        selected.extend(kept)
    ids = [r["id"] for r in selected]
    assert len(set(ids))==184 and not set(ids).intersection(r["id"] for r in previous)
    spec = dict(threshold=threshold,subjects=SUBJECTS,ids=ids,rows_sha256=digest(selected),
                sources={r["source"]:r["revision"] for r in selected})
    path = HERE/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError("Protocol changed")
    path.write_text(json.dumps(spec,indent=2)+"\n")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected))
    print(threshold)


if __name__=="__main__":
    main()
