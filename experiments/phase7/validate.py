"""Recompute targets independently from rendered task fields and check local inputs."""
import json
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from experiments.gate3.core import build_train_messages
from experiments.gate4.design import digest, read, cohorts
from experiments.phase3.prepare import grams, tokens
from experiments.phase7.generate import OUT, KEYS, SKILLS, generate
from kas_engine.prompts import alphabet, render


def solve(row):
    q = row["questions"]["q"]
    text,choices = q["instructions"].lower(),q["criteria"]
    s = row["state"]
    answers = []
    rates = {}
    for k,v in choices.items():
        if row["skill"]=="inventory":
            sent = s["sent_in_first_trip"]+s["sent_in_second_trip"]
            total = s["full_packs"]*s["units_per_pack"]+s["loose_units"]
            ok = int(v)==(sent if "not left" in text or "were dispatched" in text else total-sent)
        elif row["skill"]=="exception":
            color,points = v.split(" / ")
            rule = s["rule"].split()
            meets = int(points)>=int(rule[-2])
            ok = color==rule[1] and meets!=("newly" in text)
        elif row["skill"]=="matching":
            zone,num = v.split("-")
            equal = int(num)==s["reference_number"]
            ok = zone==s["required_zone"] and equal!=("not have" in text or "differs" in text)
        elif row["skill"]=="rate":
            rates[k] = Fraction(*map(int,v.split(" of ")))
            continue
        else:
            raise ValueError(row["skill"])
        if ok:
            answers.append(k)
    if rates:
        assert len(set(rates.values()))==4
        best = min if "least" in text or "smallest" in text else max
        answers = [best(rates,key=rates.get)]
    assert len(answers)==1
    return answers[0]


def validate(data):
    seen = set()
    signatures = {}
    for arm,rows in data.items():
        groups = defaultdict(list)
        counts = Counter()
        assert len(rows)==(256 if arm=="dev" else 1024)
        for r in rows:
            assert r["id"] not in seen
            seen.add(r["id"])
            choices = r["questions"]["q"]["criteria"]
            assert list(choices)==list(KEYS) and len(set(choices.values()))==4
            sig = json.dumps([r["state"],sorted(choices.values())],sort_keys=True)
            assert signatures.setdefault(sig,r["group_id"])==r["group_id"]
            assert solve(r)==r["expected"]["q"]
            groups[r["group_id"]].append(r)
            counts[r["skill"],r["id"][-1],solve(r)]+=1
        assert len(counts)==len(SKILLS)*2*4 and len(set(counts.values()))==1
        for pair in groups.values():
            assert len(pair)==2
            a,b = pair
            assert a["state"]==b["state"]
            assert a["questions"]["q"]["criteria"]==b["questions"]["q"]["criteria"]
            assert (solve(a)==solve(b))==(arm=="control")
    for a,b in zip(data["targeted"],data["control"],strict=True):
        assert a["group_id"]==b["group_id"] and a["id"][-1]==b["id"][-1]
        assert a["state"]==b["state"]
        assert a["questions"]["q"]["criteria"]==b["questions"]["q"]["criteria"]
    train = {r["questions"]["q"]["instructions"] for arm in ("targeted","control") for r in data[arm]}
    assert not train.intersection(r["questions"]["q"]["instructions"] for r in data["dev"])


def screen(data):
    stems = {r["questions"]["q"]["instructions"] for rows in data.values() for r in rows}
    phrases = set().union(*(grams(t) for t in stems))
    exact = {tuple(tokens(t)) for t in stems}
    prior = read("work/external/csqa.jsonl")+sum(cohorts().values(),[])
    for phase in (3,4,5):
        prior.extend(read(f"work/phase{phase}/rows.jsonl"))
    for row in prior:
        for q in row["questions"].values():
            assert tuple(tokens(q["instructions"])) not in exact
    paths = [Path("work/mcq.jsonl"),Path("work/external/glaive.candidates.jsonl")]
    paths.extend(Path(f"work/gate2/{s}.jsonl") for s in ("train","dev","cal"))
    paths.extend(Path("work/decision-index-main/decision_index/data").rglob("*.json"))
    for row in prior:
        assert not phrases.intersection(grams(json.dumps(row)))
    for path in paths:
        with path.open() as f:
            for line in f:
                assert not phrases.intersection(grams(line)), path


def main():
    from transformers import AutoTokenizer
    data = generate()
    validate(data)
    screen(data)
    tok = AutoTokenizer.from_pretrained("work/gate4/base35",local_files_only=True)
    labels,_ = alphabet(tok)
    manifest = {}
    for arm,rows in data.items():
        lengths = {}
        for mode in ("exact_qq","mixed_pq"):
            rng = random.Random(2512)
            sizes = []
            for r in rows:
                msg,y,n,_,_ = build_train_messages(r,labels,rng,mode)
                assert n==4 and KEYS[y]==solve(r)
                sizes.append(len(tok.encode(render(tok,msg),add_special_tokens=False)))
            assert max(sizes)<=1792
            lengths[mode]=dict(max_tokens=max(sizes),tokens=sum(sizes))
        manifest[arm]=dict(rows=len(rows),sha256=digest(rows),lengths=lengths)
    path = Path(__file__).with_name("manifest.json")
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise ValueError("Frozen dataset changed")
    OUT.mkdir(exist_ok=True,parents=True)
    for arm,rows in data.items():
        (OUT/f"{arm}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    path.write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main()
