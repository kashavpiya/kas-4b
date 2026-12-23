"""Cross physical display slots with key identities on fresh arithmetic sets."""
import json
import random
from pathlib import Path

from experiments.gate3.core import LAST_MAP_NOTE
from experiments.gate4.design import digest, read
from experiments.phase11.design import (history, generate as phase11, numeric, OPS, KEYS,
                                        QUESTION, expression)
from kas_engine.prompts import SYSTEM

HERE = Path(__file__).parent
OUT = Path("work/phase12")
N = 12


def excluded():
    used,sets = history()
    old = phase11()
    assert digest(old)==json.loads((HERE.parent/"phase11/manifest.json").read_text())["sha256"]
    for row in old:
        if row["view"]=="expression" and row["shift"]==0:
            opts = row["questions"]["q"]["criteria"].values()
            used.update(x.removesuffix(" cm") for x in opts)
            sets.add(tuple(sorted(numeric(x) for x in opts)))
    return used,sets


def generate():
    rng = random.Random("phase12-v1")
    used,sets = excluded()
    pool = sorted({i*j for i in range(2,21) for j in range(2,21) if 15<=i*j<=99})
    rows = []
    for op in OPS:
        for i in range(N):
            for _ in range(10000):
                vals = rng.sample(pool,4)
                key = tuple(sorted(vals))
                if key in sets:
                    continue
                if op=="*":
                    options = [[f"({x//b} * {b})" for b in range(2,26)
                                if x%b==0 and x//b<=25 and f"({x//b} * {b})" not in used] for x in vals]
                    if not all(options):
                        continue
                    expr = [rng.choice(opts) for opts in options]
                else:
                    expr = [expression(x,op,rng) for x in vals]
                if not used.intersection(expr):
                    break
            else:
                raise RuntimeError("No fresh set")
            sets.add(key)
            used.update(expr)
            block = OPS.index(op)*N+i
            for shift in range(4):
                for offset in range(4):
                    options = {KEYS[(slot+offset)%4]:expr[(slot+shift)%4]+" cm" for slot in range(4)}
                    gold = (vals.index(max(vals))-shift+offset)%4
                    rows.append(dict(id=f"{block}-{shift}-{offset}",block=block,operation=op,
                                     shift=shift,offset=offset,options=options,gold=gold))
    rng.shuffle(rows)
    return rows


def messages(row):
    payload = dict(question=QUESTION,options=row["options"])
    return [dict(role="system",content=SYSTEM),
            dict(role="user",content=json.dumps(payload,ensure_ascii=False)+LAST_MAP_NOTE)]


def validate(rows):
    used,sets = excluded()
    assert len(rows)==len({r["id"] for r in rows})==len({digest(messages(r)) for r in rows})==4*N*16
    for block in range(4*N):
        group = [r for r in rows if r["block"]==block]
        reference = next(list(r["options"].values()) for r in group if r["shift"]==r["offset"]==0)
        expr = [x.removesuffix(" cm") for x in reference]
        key = tuple(sorted(numeric(v) for v in reference))
        assert len(set(key))==4 and key not in sets and not used.intersection(expr)
        assert all(e.split()[1]==OPS[block//N] for e in expr)
        sets.add(key)
        used.update(expr)
        cells = set()
        for r in group:
            s,t = r["shift"],r["offset"]
            assert r["id"]==f"{block}-{s}-{t}" and r["operation"]==OPS[block//N]
            assert s in range(4) and t in range(4)
            opts = json.loads(messages(r)[1]["content"].removesuffix(LAST_MAP_NOTE))["options"]
            assert list(opts)==list(KEYS[t:]+KEYS[:t])
            assert list(opts.values())==reference[s:]+reference[:s]
            best = max(opts,key=lambda k:numeric(opts[k]))
            assert KEYS.index(best)==r["gold"]
            cells.add((list(opts).index(best),best))
        assert len(cells)==16


def checked():
    rows = read(OUT/"rows.jsonl")
    assert digest(rows)==json.loads((HERE/"manifest.json").read_text())["sha256"]
    validate(rows)
    return rows


if __name__=="__main__":
    rows = generate()
    validate(rows)
    spec = dict(operations=list(OPS),sets_per_operation=N,rows=len(rows),sha256=digest(rows))
    path = HERE/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError("Frozen design changed")
    path.write_text(json.dumps(spec,indent=2)+"\n")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
