"""Fresh expression sets crossed with display format and cyclic position."""
import json
import random
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from experiments.gate4.design import read,digest
from experiments.phase10.check import length
from experiments.phase10.design import expression,KEYS,OPS,generate as prior_rows

HERE = Path(__file__).parent
OUT = Path("work/phase11")
FORMATS = ("expression","annotated","result")
N = 12
QUESTION = "Which option represents the greatest length?"


def history():
    old = prior_rows()
    assert digest(old)==json.loads((HERE.parent/"phase10/manifest.json").read_text())["sha256"]
    expressions = set()
    sets = set()
    for row in old:
        if row["view"]=="largest":
            options = row["questions"]["q"]["criteria"].values()
            expressions.update(v.removesuffix(" cm") for v in options)
            sets.add(tuple(sorted(int(length(v)/10) for v in options)))
    return expressions,sets


def generate():
    rng = random.Random("kas-phase11-v1")
    used,sets = history()
    pool = sorted({i*j for i in range(3,16) for j in range(2,13) if 15<=i*j<=99})
    rows = []
    for op in OPS:
        for index in range(N):
            for _ in range(10000):
                values = rng.sample(pool,4)
                key = tuple(sorted(values))
                if op=="*":
                    factors = [[f"({x//b} * {b})" for b in range(2,21)
                                if x%b==0 and x//b<=20 and f"({x//b} * {b})" not in used] for x in values]
                    if not all(factors):
                        continue
                    expr = [rng.choice(f) for f in factors]
                else:
                    expr = [expression(x,op,rng) for x in values]
                if key not in sets and not used.intersection(expr):
                    break
            else:
                raise RuntimeError("Exhausted expression pool")
            used.update(expr)
            sets.add(key)
            block = OPS.index(op)*N+index
            for fmt in FORMATS:
                options = [dict(expression=e,annotated=f"{e} = {x}",result=str(x))[fmt]+" cm"
                           for e,x in zip(expr,values)]
                for shift in range(4):
                    choices = dict(zip(KEYS,options[shift:]+options[:shift]))
                    gold = KEYS[(values.index(max(values))-shift)%4]
                    rows.append(dict(id=f"p11-{block}-{fmt}-{shift}",block=block,
                        operation=op,view=fmt,shift=shift,skill="arithmetic",state={},
                        source="original_synthetic",split="dev",revision="v1",
                        questions={"q":dict(type="choice",instructions=QUESTION,criteria=choices)},
                        expected={"q":gold}))
    rng.shuffle(rows)
    return rows


def numeric(text):
    parts = text.removesuffix(" cm").split(" = ")
    if len(parts)==2:
        assert length(parts[0]+" cm")==Fraction(parts[1])*10
    return int(length(parts[0]+" cm")/10)


def validate(rows):
    used,sets = history()
    groups = defaultdict(dict)
    assert len(rows)==len({digest(r["questions"]) for r in rows})==len(OPS)*N*12
    for r in rows:
        q = r["questions"]["q"]
        assert q["instructions"]==QUESTION and list(q["criteria"])==list(KEYS)
        opts = list(q["criteria"].values())
        values = [numeric(t) for t in opts]
        assert len(set(values))==4 and KEYS[values.index(max(values))]==r["expected"]["q"]
        assert r["operation"]==OPS[r["block"]//N]
        groups[r["block"]][r["view"],r["shift"]]=opts
    for i in range(4*N):
        views = groups[i]
        expr = [v.removesuffix(" cm") for v in views["expression",0]]
        assert all(v.split()[1]==OPS[i//N] for v in expr)
        values = [numeric(v) for v in views["expression",0]]
        assert not used.intersection(expr) and tuple(sorted(values)) not in sets
        used.update(expr)
        sets.add(tuple(sorted(values)))
        for fmt in FORMATS:
            base = views[fmt,0]
            assert [numeric(v) for v in base]==values
            for j in range(4):
                assert views[fmt,j]==base[j:]+base[:j]
        assert views["annotated",0]==[f"{e} = {v} cm" for e,v in zip(expr,values)]
        assert views["result",0]==[f"{v} cm" for v in values]


def checked():
    rows = read(OUT/"rows.jsonl")
    assert digest(rows)==json.loads((HERE/"manifest.json").read_text())["sha256"]
    validate(rows)
    return rows


if __name__=="__main__":
    rows = generate()
    validate(rows)
    spec = dict(operations=list(OPS),formats=list(FORMATS),sets_per_operation=N,rows=len(rows),sha256=digest(rows))
    path = HERE/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=spec:
        raise ValueError("Frozen design changed")
    path.write_text(json.dumps(spec,indent=2)+"\n")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
