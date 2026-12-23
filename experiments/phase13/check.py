"""Check the actual JSON, option order, expected answer and full factorial coverage."""
import json
import re
from collections import defaultdict

from experiments.phase13.design import (FAMILIES,N,LAYOUTS,OPS,KEYS,exclusions,read,
                                        LAST_MAP_NOTE,numeric,messages,digest)


def solve(f,q,options):
    if f in OPS:
        return max(options,key=numeric)
    names = [s for s in re.findall(r"[A-Z][a-z]+",q) if s in options]
    if f=="queue":
        return names[:4][names[:4].index(names[-1])-1]
    if f=="swap":
        return re.search(r"and (\w+) the red bag",q)[1]
    if f=="intersection":
        answer, = set(names[:2]) & set(names[2:])
        return answer
    if f=="chain":
        answer, = set(options)-set(re.findall(r"(\w+) finished before",q))
        return answer
    raise ValueError(f)


def validate(rows):
    assert len(rows)==len({r["id"] for r in rows})==len({digest(messages(r)) for r in rows})==2304
    used,sets = exclusions()
    groups = defaultdict(dict)
    for r in rows:
        payload = messages(r)[1]["content"].removesuffix(LAST_MAP_NOTE)
        opts = json.loads(payload)["options"]
        q = r["question"]
        inline = json.dumps(dict(question=q,options=r["options"]))
        assert payload.replace(",\n",", ").replace("\n","")==inline
        assert payload.count("\n")==dict(inline=0,boundary=1,lines=5)[r["layout"]]
        assert r["family"]==FAMILIES[r["block"]//N]
        assert KEYS[r["gold"]] in opts and opts[KEYS[r["gold"]]]==solve(r["family"],q,list(opts.values()))
        groups[r["block"]][r["layout"],r["shift"],r["offset"]]=r
    for i in range(len(FAMILIES)*N):
        group = groups[i]
        base = group["inline",0,0]
        values = list(base["options"].values())
        assert len(set(values))==4
        if base["family"] in OPS:
            expr = {v.removesuffix(" cm") for v in values}
            key = tuple(sorted(numeric(v) for v in values))
            assert len(set(key))==4 and key not in sets and not used.intersection(expr)
            sets.add(key)
            used.update(expr)
        for layout in LAYOUTS:
            cells = set()
            for shift in range(4):
                for offset in range(4):
                    r = group[layout,shift,offset]
                    assert r["question"]==base["question"]
                    assert list(r["options"])==list(KEYS[offset:]+KEYS[:offset])
                    assert list(r["options"].values())==values[shift:]+values[:shift]
                    cells.add((r["gold"],list(r["options"]).index(KEYS[r["gold"]])))
            assert len(cells)==16
