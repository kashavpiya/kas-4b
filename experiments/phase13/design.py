"""Match every layout on the same question, letter assignment and option order."""
import json
import random
from pathlib import Path

from experiments.gate3.core import LAST_MAP_NOTE
from experiments.gate4.design import digest, read
from experiments.phase12.design import excluded, generate as prior, numeric, OPS, KEYS, QUESTION, expression
from kas_engine.prompts import SYSTEM

HERE = Path(__file__).parent
OUT = Path("work/phase13")
LAYOUTS = ("inline","boundary","lines")
FAMILIES = (*OPS,"queue","swap","intersection","chain")
N = 6
NAMES = "Ash Beck Cora Dove Enzo Fern Glen Hope Ivo Jade Kai Leon Mina Noor Owen Plum Quinn Rose Sage Theo".split()


def exclusions():
    used,sets = excluded()
    old = prior()
    assert digest(old)==json.loads((HERE.parent/"phase12/manifest.json").read_text())["sha256"]
    for row in old:
        if row["shift"]==row["offset"]==0:
            opts = row["options"].values()
            used.update(v.removesuffix(" cm") for v in opts)
            sets.add(tuple(sorted(numeric(v) for v in opts)))
    return used,sets


def arithmetic(rng,op,used,sets):
    for _ in range(10000):
        if op=="*":
            factors = [rng.sample(range(3,26),2) for _ in range(4)]
            vals = [a*b for a,b in factors]
            expr = [f"({a} * {b})" for a,b in factors]
        else:
            vals = rng.sample(range(15,100),4)
            expr = [expression(x,op,rng) for x in vals]
        key = tuple(sorted(vals))
        if max(vals)>125 or len(set(vals))<4 or key in sets or used.intersection(expr):
            continue
        used.update(expr)
        sets.add(key)
        opts = [v+" cm" for v in expr]
        return QUESTION,opts,opts[vals.index(max(vals))]
    raise ValueError("No unused set")


def verbal(rng,f):
    names = rng.sample(NAMES,4)
    a,b,c,d = names
    if f=="queue":
        q = f"The line from front to back is {a}, {b}, {c}, {d}. Who stands immediately ahead of {c}?"
        answer = b
    elif f=="swap":
        q = f"{a} has the blue bag and {b} the red bag. They trade bags. {c} and {d} keep their own green bags. Who now has the blue bag?"
        answer = b
    elif f=="intersection":
        x,y = rng.sample([a,b],2),rng.sample([b,c],2)
        q = f"{x[0]} and {x[1]} signed up for pottery. {y[0]} and {y[1]} signed up for chess. Who signed up for both?"
        answer = b
    else:
        facts = [f"{a} finished before {b}.",f"{b} finished before {c}.",f"{c} finished before {d}."]
        rng.shuffle(facts)
        q = " ".join(facts)+" Who finished last?"
        answer = d
    return q,names,answer


def generate():
    rng = random.Random("phase13-v1")
    used,sets = exclusions()
    rows = []
    for fi,f in enumerate(FAMILIES):
        for i in range(N):
            q,options,answer = arithmetic(rng,f,used,sets) if f in OPS else verbal(rng,f)
            rng.shuffle(options)
            block = fi*N+i
            for shift in range(4):
                for offset in range(4):
                    opts = {KEYS[(j+offset)%4]:options[(j+shift)%4] for j in range(4)}
                    gold = next(KEYS.index(k) for k,v in opts.items() if v==answer)
                    for layout in LAYOUTS:
                        rows.append(dict(id=f"{block}-{shift}-{offset}-{layout}",family=f,block=block,
                                         shift=shift,offset=offset,layout=layout,question=q,options=opts,gold=gold))
    rng.shuffle(rows)
    return rows


def messages(r):
    options = json.dumps(r["options"])
    if r["layout"]=="boundary":
        options = "{\n"+options[1:]
    elif r["layout"]=="lines":
        options = json.dumps(r["options"],indent=0)
    payload = '{"question": '+json.dumps(r["question"])+', "options": '+options+'}'
    return [dict(role="system",content=SYSTEM),dict(role="user",content=payload+LAST_MAP_NOTE)]


def checked():
    rows = read(OUT/"rows.jsonl")
    assert digest(rows)==json.loads((HERE/"manifest.json").read_text())["sha256"]
    from experiments.phase13.check import validate
    validate(rows)
    return rows


if __name__=="__main__":
    from experiments.phase13.check import validate
    rows = generate()
    validate(rows)
    spec = dict(families=list(FAMILIES),layouts=list(LAYOUTS),sets_per_family=N,
                rows=len(rows),sha256=digest(rows))
    path = HERE/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError("Changed design")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    path.write_text(json.dumps(spec,indent=2)+"\n")
