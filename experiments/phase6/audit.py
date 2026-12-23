"""Offline audit of matched, unconditionally scored development pairs."""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiments.gate4.design import read, digest, MODES
from experiments.phase3.report import SEEDS
from experiments.phase5.prepare import margin

HERE = Path(__file__).parent
ARMS = ("once_lastmap", "exact_lastmap")


def inspect(pair, gold, n, cutoff):
    first, second = (pair[key] for key in ARMS)
    for arm in (first, second):
        p = arm["probs"]
        assert len(p)==n and all(0<=x<=1 for x in p)
        assert math.isclose(sum(p),1,abs_tol=1e-5) and p.index(max(p))==arm["pred"]
    a,b = first["pred"],second["pred"]
    stats = Counter(pairs=1, first_wrong=int(a!=gold), repeat_wrong=int(b!=gold))
    if a==b:
        stats["stable_correct" if a==gold else "stable_wrong"] += 1
    elif a!=gold and b!=gold:
        stats["wrong_to_other_wrong"] += 1
    else:
        event = "repair" if b==gold else "damage"
        stats[event] += 1
        probs = first["probs"]
        if margin(probs)<=cutoff:
            stats[event+"_routed"] += 1
        if probs[b]==max(x for i,x in enumerate(probs) if i!=a):
            stats[event+"_runner_up"] += 1
        if max(probs)>=.8:
            stats[event+"_confident"] += 1
        if max(second["probs"])>max(probs):
            stats[event+"_confidence_up"] += 1
    return stats


def summarize(events):
    c = Counter(questions=1)
    for e in events:
        c.update(e)
    for key in ("repair","damage","first_wrong"):
        if c[key]>=2:
            c[key+"_majority"] += 1
        if c[key]==3:
            c[key+"_unanimous"] += 1
    if c["first_wrong"]==c["repeat_wrong"]==3:
        c["never_correct"] += 1
    return c


def main():
    cutoff = json.loads((HERE.parent/"phase5/manifest.json").read_text())["threshold"]
    seen = set()
    stats = defaultdict(Counter)
    shared = Counter()
    review = []
    for phase in ("phase4","phase5"):
        root = Path("work")/phase
        spec = json.loads((HERE.parent/phase/"manifest.json").read_text())
        rows = read(root/"rows.jsonl")
        assert digest(rows)==spec["rows_sha256"]
        ids = [r["id"] for r in rows]
        assert ids==spec["ids"] and len(set(ids))==len(ids) and not seen.intersection(ids)
        seen.update(ids)
        runs = {m:[read(root/f"q35-{s}-{m}.jsonl") for s in SEEDS] for m in MODES}
        for group in runs.values():
            for run in group:
                assert [r["id"] for r in run]==ids
        for i,row in enumerate(rows):
            q = row["questions"]["q"]
            gold = list(q["criteria"]).index(row["expected"]["q"])
            domain = row["domain"]
            source = "csqa" if domain=="commonsense_qa" else "mmlu"
            text = q["instructions"]
            tags = [source,phase+"/"+source,"domain/"+domain]
            for label,pattern in (("digit",r"\d"),("negative",r"\b(not|except|least|false|incorrect)\b")):
                tag = source+"/"+("" if re.search(pattern,text,re.I) else "no_")+label
                tags.extend([tag,phase+"/"+tag])
            predictions = []
            for mode,group in runs.items():
                pairs = [run[i] for run in group]
                assert all(r["gold"]==gold and r["domain"]==domain for r in pairs)
                counts = summarize([inspect(r,gold,len(q["criteria"]),cutoff) for r in pairs])
                preds = [r[k]["pred"] for r in pairs for k in ARMS]
                if len(set(preds))==1 and preds[0]!=gold:
                    counts["same_wrong_all_six"] += 1
                predictions.extend(preds)
                for tag in tags:
                    stats[mode+"/"+tag].update(counts)
            if gold not in predictions:
                review.append(dict(phase=phase,id=row["id"],domain=domain,
                                   same_wrong=len(set(predictions))==1))
                for tag in tags:
                    shared[tag+"/never_correct"] += 1
                    if len(set(predictions))==1:
                        shared[tag+"/same_wrong"] += 1
    assert len(seen)==440
    for c in stats.values():
        assert c["pairs"]==3*c["questions"]
        assert c["repair"]-c["damage"]==c["first_wrong"]-c["repeat_wrong"]
    local = Path("work/phase6")
    local.mkdir(exist_ok=True)
    (local/"review.jsonl").write_text("".join(json.dumps(r)+"\n" for r in review))
    result = dict(threshold=cutoff,shared=shared,counts=stats)
    (HERE/"results.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()
