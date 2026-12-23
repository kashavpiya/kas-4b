"""Validate each displayed problem independently of the arithmetic generator."""
import json
import operator
from collections import Counter, defaultdict
from fractions import Fraction

from experiments.gate4.design import digest,read
from experiments.phase10.design import OUT,HERE,OPS,VIEWS,N,KEYS


def length(text):
    value,unit = text.rsplit(" ",1)
    if value.startswith("("):
        a,op,b = value[1:-1].split()
        num = {"+":operator.add,"-":operator.sub,"*":operator.mul,"/":operator.truediv}[op](Fraction(a),Fraction(b))
    else:
        num = Fraction(value)
    return num*{"mm":1,"cm":10}[unit]


def validate(rows):
    groups = defaultdict(dict)
    counts = Counter()
    assert len(rows)==len({r["id"] for r in rows})==N*len(OPS)*len(VIEWS)
    for r in rows:
        q = r["questions"]["q"]
        opts = q["criteria"]
        assert list(opts)==list(KEYS)
        values = [length(x) for x in opts.values()]
        assert len(set(values))==4
        text = q["instructions"]
        if "equals" in text:
            target = length(text.split("equals ")[1].rstrip("?"))
        elif "smallest" in text:
            target = min(values)
        else:
            assert "greatest" in text
            target = max(values)
        key = KEYS[values.index(target)]
        assert key==r["expected"]["q"]
        groups[r["block"],r["operation"]][r["view"]]=values
        counts[r["operation"],r["view"],key]+=1
    for op in OPS:
        for view in VIEWS:
            assert all(counts[op,view,k]==6 for k in KEYS)
        for i in range(N):
            v = groups[i,op]
            a = v["largest"]
            assert a==v["supplied"]==v["units"]==v["smallest"]==v["noise"]==groups[i,"+"]["largest"]
            assert sorted(a)==v["copy"]==v["calculate"]
            assert v["rotate"] in [a[j:]+a[:j] for j in range(1,4)]


def checked():
    rows = read(OUT/"rows.jsonl")
    assert digest(rows)==json.loads((HERE/"manifest.json").read_text())["sha256"]
    validate(rows)
    previous = set()
    for src in ("phase7/targeted","phase7/control","phase7/dev","phase9/rows","phase3/rows","phase4/rows","phase5/rows"):
        previous.update(digest(r["questions"]) for r in read("work/"+src+".jsonl"))
    assert all(digest(r["questions"]) not in previous for r in rows)
    return rows


if __name__=="__main__":
    rows = checked()
    print(len(rows),len({digest(r["questions"]) for r in rows}))
