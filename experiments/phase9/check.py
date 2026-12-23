"""Recompute answers from the displayed prose, independently of scenario generation."""
import json
import re
from collections import defaultdict
from datetime import datetime,timedelta
from fractions import Fraction
from itertools import permutations

from experiments.gate4.design import read,digest
from experiments.phase3.prepare import grams
from experiments.phase9.design import HERE,OUT,FAMILIES,LETTERS


def solve(row):
    q = row["questions"]["q"]
    text = q["instructions"].removeprefix("The page is not numbered. ")
    f = row["skill"]
    if f=="shifts":
        crews = [set(x) for x in re.findall(r"crew is (\w+) and (\w+)",text)]
        ans, = crews[0]&crews[1] if "both days" in text else crews[0]-crews[1]
    elif f=="ballots":
        votes = re.findall(r"(\w+): ([a-z, ]+)\.",text)
        ans, = [name for name,v in votes if v.count("yes")== (2 if "fail" in text else 3)]
    elif f=="playlist":
        seq = text.split(": ")[1].split(".")[0].split(" / ")
        anchor = text.split()[-1].rstrip("?")
        ans = seq[seq.index(anchor)+(1 if "after" in text else -1)]
    elif f=="transfers":
        chain = re.findall(r"to (\w+)",text)
        ans = chain[0 if "no longer" in text else 1]
    elif f=="clock":
        base = datetime.strptime(re.search(r"\d+:\d+",text)[0],"%H:%M")
        offset = timedelta(minutes=int(re.search(r"(\d+) minutes",text)[1]))
        ans = (base-offset if "earlier" in text else base+offset).strftime("%H:%M")
    elif f=="fares":
        fee,rate,distance = map(int,re.findall(r"\d+",text))
        ans = str(sum([rate]*distance)+(0 if "waived" in text else fee))
    elif f=="pace":
        speed = {n:Fraction(int(k),int(m)) for n,k,m in re.findall(r"(\w+) runs (\d+) km in (\d+)",text)}
        ans = (max if "fewest" in text else min)(speed,key=speed.get)
    elif f=="mixtures":
        ratio = {n:Fraction(int(a),int(b)) for n,a,b in re.findall(r"(\w+) uses (\d+) red and (\d+)",text)}
        ans = (min if "of red" in text else max)(ratio,key=ratio.get)
    else:
        raise ValueError(f)
    key, = [k for k,v in q["criteria"].items() if v==ans]
    return key


def validate(rows):
    assert len({r["id"] for r in rows})==len(rows)==384
    pairs = defaultdict(dict)
    for r in rows:
        assert solve(r)==r["expected"]["q"]
        pairs[r["group_id"]][r["id"][-1]]=r
    assert len(pairs)==192
    blocks = defaultdict(list)
    for pair in pairs.values():
        a,b = pair["0"],pair["1"]
        assert a["questions"]["q"]["criteria"]==b["questions"]["q"]["criteria"]
        assert (a["skill"],a["neutral"])==(b["skill"],b["neutral"])
        blocks[a["skill"],a["neutral"]].append((solve(a),solve(b)))
    for f in FAMILIES:
        for neutral in (False,True):
            assert sorted(blocks[f,neutral])==list(permutations(LETTERS,2))


def checked():
    rows = read(OUT/"rows.jsonl")
    assert digest(rows)==json.loads((HERE/"manifest.json").read_text())["sha256"]
    validate(rows)
    phrases = set().union(*(grams(r["questions"]["q"]["instructions"]) for r in rows))
    for path in ["phase7/targeted","phase7/control","phase7/dev","phase3/rows","phase4/rows","phase5/rows"]:
        for old in read("work/"+path+".jsonl"):
            assert not phrases.intersection(grams(old["questions"]["q"]["instructions"]))
    return rows


if __name__=="__main__":
    print(len(checked()),"validated")
