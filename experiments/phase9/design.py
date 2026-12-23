"""New synthetic transfer tasks. No Phase 7 generators, model outputs or evaluation text."""
import json
import random
from fractions import Fraction
from itertools import permutations
from pathlib import Path

from experiments.gate4.design import digest

HERE = Path(__file__).parent
OUT = Path("work/phase9")
FAMILIES = ("shifts","ballots","playlist","transfers","clock","fares","pace","mixtures")
N = 24
LETTERS = "ABCD"
NAMES = "Ada Bo Cam Dee Eli Flo Gus Hui Ira Jo Kit Lou Mia Ned Ola Paz Ren Sol Tia Val".split()


def task(f,r):
    names = r.sample(NAMES,4)
    if f=="shifts":
        days = r.sample("Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),2)
        a,b = days
        groups = [names[:2],names[1:3]]
        for g in groups:
            r.shuffle(g)
        return (f"The {a} crew is {' and '.join(groups[0])}. The {b} crew is {' and '.join(groups[1])}.",
                ["Who works both days?",f"Who works on {a} but not on {b}?"],
                names,[names[1],names[0]])
    if f=="ballots":
        # A simple majority passes. A unanimous vote is required after the change.
        rows = []
        for n in range(4):
            votes = ["yes"]*n+["no"]*(3-n)
            r.shuffle(votes)
            rows.append(", ".join(votes))
        return ("Each proposal received three votes. A proposal needs at least two yes votes to pass.",
                ["Which vote record passed unanimously?",
                 "Which record passed originally but would fail if every vote had to be yes?"],
                rows,[rows[3],rows[2]])
    if f=="playlist":
        anchor = r.choice(["Intro","Prelude","Opening","Overture"])
        tracks = names[:2]+[anchor]+names[2:]
        return ("The set runs from left to right: "+" / ".join(tracks)+".",
                [f"Which artist plays immediately after {anchor}?",
                 f"Which artist plays immediately before {anchor}?"],names,[names[2],names[1]])
    if f=="transfers":
        obj = r.choice(["trophy","key","pennant","map"])
        return (f"{names[0]} gives the {obj} to {names[1]}, who passes it to {names[2]}. "
                f"{names[3]} watches without taking it.",
                [f"Who holds the {obj} at the end?",
                 f"Who received the {obj} but no longer holds it?"],names,[names[2],names[1]])
    if f=="clock":
        h,m = r.randrange(8,19),r.randrange(60)
        minutes = r.randrange(17,55)
        def clock(x):
            return f"{x//60:02}:{x%60:02}"
        t = 60*h+m
        options = [clock(t+x) for x in (minutes,-minutes,minutes-10,10-minutes)]
        return (f"The reference time is {clock(t)} on a 24-hour clock.",
                [f"What time is {minutes} minutes later?",f"What time is {minutes} minutes earlier?"],
                options,options[:2])
    if f=="fares":
        fee,rate,km = r.randrange(2,10),r.randrange(2,9),r.randrange(4,17)
        cost = rate*km
        choices = [str(v) for v in (cost+fee,cost,cost+fee+1,cost-1)]
        return (f"A ride costs {fee} credits to start plus {rate} credits per kilometer. You travel {km} kilometers.",
                ["How many credits does the ride cost in total?",
                 "How many credits would you pay if the starting charge were waived?"],choices,choices[:2])
    if f=="pace":
        pairs = [(r.randint(2,12),r.randint(15,60)) for _ in names]
        scores = [Fraction(m,k) for k,m in pairs]
        context = " ".join(f"{n} runs {k} km in {m} minutes." for n,(k,m) in zip(names,pairs))
        questions = ["Who takes the fewest minutes per kilometer?",
                     "Who takes the most minutes per kilometer?"]
    elif f=="mixtures":
        pairs = [(r.randint(2,18),r.randint(2,18)) for _ in names]
        scores = [Fraction(a,a+b) for a,b in pairs]
        context = "Recipes list red and white paint in equal-sized scoops. "+" ".join(
            f"{n} uses {a} red and {b} white." for n,(a,b) in zip(names,pairs))
        questions = ["Whose mixture has the smallest proportion of red?",
                     "Whose mixture has the smallest proportion of white?"]
    else:
        raise ValueError(f)
    if len(set(scores))!=4:
        return task(f,r)
    return context,questions,names,[names[scores.index(fn(scores))] for fn in (min,max)]


def generate():
    rows = []
    seen = set()
    for family in FAMILIES:
        rng = random.Random("phase9-v1-"+family)
        positions = list(permutations(range(4),2))
        rng.shuffle(positions)
        for i in range(N):
            context,questions,options,answers = task(family,rng)
            while context in seen:
                context,questions,options,answers = task(family,rng)
            if family=="ballots":
                # Vary committee identifiers rather than repeating identical vote records.
                names = rng.sample(NAMES,4)
                records = [f"{n}: {v}." for n,v in zip(names,options)]
                rng.shuffle(records)
                context += " "+" ".join(records)
                options,answers = names,[names[3],names[2]]
                questions = ["Whose proposal passed unanimously?",
                             "Whose proposal passed but would fail under a unanimous voting rule?"]
            assert context not in seen and len(set(options))==4 and answers[0]!=answers[1]
            seen.add(context)
            other = [o for o in options if o not in answers]
            rng.shuffle(other)
            order = dict(zip(positions[i%12],answers))
            choices = dict(zip(LETTERS,[order[j] if j in order else other.pop() for j in range(4)]))
            group = f"p9-{family}-{i}"
            neutral = i>=12
            prefix = "The page is not numbered. " if neutral else ""
            for j in range(2):
                text = prefix+context+" "+questions[j]
                rows.append(dict(id=f"{group}-{j}",group_id=group,skill=family,domain="transfer",
                    source="original_synthetic",revision="v1",split="dev",state={},neutral=neutral,
                    questions={"q":dict(type="choice",instructions=text,criteria=choices)},
                    expected={"q":LETTERS[list(choices.values()).index(answers[j])]}))
    random.Random(2512).shuffle(rows)
    return rows


if __name__=="__main__":
    rows = generate()
    manifest = dict(families=FAMILIES,scenarios_per_family=N,rows=len(rows),sha256=digest(rows))
    p = HERE/"manifest.json"
    if p.exists() and json.loads(p.read_text())!=manifest:
        raise ValueError("Changed cohort")
    p.write_text(json.dumps(manifest,indent=2)+"\n")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
