"""Fresh public validation subjects, literal source ordering and matched JSON."""
import hashlib
import json
import random
from pathlib import Path

from experiments.gate3.core import LAST_MAP_NOTE
from experiments.phase3.prepare import candidates,eligible,screen
from experiments.gate4.design import read,digest
from kas_engine.prompts import REPEAT, messages_for

HERE = Path(__file__).parent
OUT = Path("work/phase14")
KEYS = "ABCD"
SUBJECTS = ("professional_law miscellaneous medical_genetics college_computer_science "
            "computer_security college_mathematics jurisprudence human_sexuality "
            "professional_medicine anatomy global_facts management abstract_algebra "
            "college_physics high_school_computer_science econometrics").split()
N = 8
MODES = ("single","repeated")
LAYOUTS = ("inline","lines")


def select():
    prev = []
    for phase in ("phase3","phase4","phase5"):
        spec = json.loads((HERE.parent/phase/"manifest.json").read_text())
        rows = read(f"work/{phase}/rows.jsonl")
        assert digest(rows)==spec["rows_sha256"]
        prev.extend(rows)
    assert not set(SUBJECTS).intersection(r["domain"] for r in prev)
    sha = hashlib.sha256(Path("work/phase3/dev.parquet").read_bytes()).hexdigest()
    assert sha==json.loads((HERE.parent/"phase3/manifest.json").read_text())["parquet_sha256"]
    pool = sorted((r for r in candidates(SUBJECTS) if r["source"]=="cais/mmlu" and eligible(r)),
                  key=lambda r:r["id"])
    accept = screen(pool,prev)
    items = []
    for family in SUBJECTS:
        kept = []
        for r in pool:
            if r["domain"]==family and accept(r):
                kept.append(r)
                if len(kept)==N:
                    break
        assert len(kept)==N, (family,len(kept))
        items.extend(kept)
    ids = {r["id"] for r in items}
    assert len(ids)==N*len(SUBJECTS) and not ids.intersection(r["id"] for r in prev)
    return items


def expand(items):
    rows = []
    for i,r in enumerate(items):
        q = r["questions"]["q"]
        assert list(q["criteria"])==list(KEYS)
        for mode in MODES:
            for layout in LAYOUTS:
                rows.append(dict(id=f"{r['id']}-{mode}-{layout}",index=i,mode=mode,layout=layout,
                    question=q["instructions"],options=q["criteria"],gold=KEYS.index(r["expected"]["q"])))
    random.Random(2512).shuffle(rows)
    return rows


def messages(r):
    payload = dict(question=r["question"],options=r["options"])
    msg = messages_for(payload,False)
    body = msg[1]["content"]
    if r["layout"]=="lines":
        inline = json.dumps(r["options"],ensure_ascii=False)
        assert body.endswith(inline+"}")
        body = body.removesuffix(inline+"}")+json.dumps(r["options"],ensure_ascii=False,indent=0)+"}"
    msg[1]["content"] = body+REPEAT+body if r["mode"]=="repeated" else body+LAST_MAP_NOTE
    return msg


def validate(rows):
    assert len(rows)==len({r["id"] for r in rows})==len(SUBJECTS)*N*4
    for r in rows:
        payload = dict(question=r["question"],options=r["options"])
        reference = messages_for(payload,r["mode"]=="repeated")
        if r["mode"]=="single":
            reference[1]["content"]+=LAST_MAP_NOTE
        msg = messages(r)
        assert msg[0]==reference[0]
        assert msg[1]["content"].replace(",\n",", ").replace("{\n","{").replace("\n}","}")==reference[1]["content"]
        if r["layout"]=="inline":
            assert msg==reference


def checked():
    items = read(OUT/"items.jsonl")
    assert digest(items)==json.loads((HERE/"manifest.json").read_text())["sha256"]
    rows = expand(items)
    validate(rows)
    return rows


if __name__=="__main__":
    items = select()
    validate(expand(items))
    spec = dict(sha256=digest(items),subjects=SUBJECTS,per_subject=N,source=items[0]["source"],
                revision=items[0]["revision"],ids=[r["id"] for r in items])
    path = HERE/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError("Changed design")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"items.jsonl").write_text("".join(json.dumps(r)+"\n" for r in items))
    path.write_text(json.dumps(spec,indent=2)+"\n")
