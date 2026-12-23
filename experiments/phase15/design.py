"""Freeze a v1 anchor, fresh CommonsenseQA and the Phase 14 regression panel."""
import json
from pathlib import Path
from experiments.phase3.prepare import eligible,screen
from experiments.phase8.report import sha
from experiments.gate4.design import read,digest

HERE = Path(__file__).parent
OUT = Path("work/phase15")
V1 = Path("work/kas-4b")
REV = "d0979b70aa06adca5553110f40745c040786b63e"
WEIGHT = "92cb90ec3db42e857cf60a3c8820aa5a29b527fede11c2fbc76572321bb3bfdb"
ARMS = ("targeted","control","starting","q3_mixed")
SEEDS = (2512,2513,2514)
N = 160


def select():
    prev = []
    for phase in ("phase3","phase4","phase5"):
        rows = read(f"work/{phase}/rows.jsonl")
        assert digest(rows)==json.loads((HERE.parent/phase/"manifest.json").read_text())["rows_sha256"]
        prev.extend(rows)
    mmlu = read("work/phase14/items.jsonl")
    assert digest(mmlu)==json.loads((HERE.parent/"phase14/manifest.json").read_text())["sha256"]
    previous = prev+mmlu
    used = {r["group_id"] for r in previous}
    pool = [r for r in read("work/external/csqa.jsonl")[400:] if r["group_id"] not in used and eligible(r)]
    accept = screen(pool,previous)
    available = [r for r in pool if accept(r)]
    fresh = available[:N]
    print("Eligible unused concepts:",len(available))
    assert len(fresh)==N and len(mmlu)==128
    assert len(set(r["group_id"] for r in fresh))==N
    for k in ("group_id","id"):
        assert not {r[k] for r in fresh}.intersection(r[k] for r in previous+read("work/external/csqa.jsonl")[:400])
    return fresh+mmlu


def checked():
    rows = read(OUT/"items.jsonl")
    spec = json.loads((HERE/"manifest.json").read_text())
    assert digest(rows)==spec["sha256"] and [r["id"] for r in rows]==spec["ids"]
    return rows


if __name__=="__main__":
    assert sha(V1/"model.safetensors")==WEIGHT
    items = select()
    spec = dict(v1_revision=REV,v1_sha256=WEIGHT,sha256=digest(items),ids=[r["id"] for r in items],
                revisions={r["source"]:r["revision"] for r in items},seeds=list(SEEDS))
    path = HERE/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError("Changed panel")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"items.jsonl").write_text("".join(json.dumps(r)+"\n" for r in items))
    path.write_text(json.dumps(spec,indent=2)+"\n")
