"""Original paired decision tasks. No benchmark or model input is read here."""
import json
import random
from pathlib import Path
from string import ascii_uppercase

OUT = Path("work/phase7")
SKILLS = ("exception","inventory","rate","matching")
KEYS = "ABCD"


def scenario(skill, rng, dev):
    if skill=="exception":
        limit = rng.randint(12,95)
        tag = rng.choice(["green","orange","blue","red"])
        other = rng.choice(["silver","purple","black"])
        rows = [f"{color} / {limit+offset}" for color in (tag,other)
                for offset in (rng.randint(0,2),-rng.randint(1,3))]
        noun = "parcel" if dev else "crate"
        state = dict(format="color / points",rule=f"Only {tag} entries qualify. They need at least {limit} points.")
        prompts = (("Choose the qualifying parcel.", "Which parcel meets the rule?",
                    "Keeping the color requirement, waive only the score minimum. Which parcel newly qualifies?")
                   if dev else ("Which crate satisfies both requirements?", "Select the crate eligible under this policy.",
                                "Except for the points minimum, keep all requirements. Which crate becomes newly eligible?"))
        return state,rows,prompts
    if skill=="inventory":
        batches,size,extra = rng.randint(3,18),rng.randint(4,22),rng.randint(1,11)
        total = batches*size+extra
        used = rng.choice([u for u in range(2,total-1) if abs(total-2*u)>2])
        direction = rng.choice([-1,1])
        rows = [str(x) for x in (total-used,used,total-used+direction,used-direction)]
        state = dict(full_packs=batches,units_per_pack=size,loose_units=extra,sent_in_first_trip=used//2,sent_in_second_trip=used-used//2)
        prompts = (("Count all units left at the depot after dispatch.", "How many units remain in storage?",
                    "How many units were dispatched instead of retained?") if dev else
                   ("How many individual units remain after shipping?", "Count the units still on hand.",
                    "How many individual units are NOT left because they were sent?"))
        return state,rows,prompts
    if skill=="rate":
        from fractions import Fraction
        while True:
            denominators = rng.sample(range(9,45),4)
            target = rng.uniform(.32,.83)
            pairs = [(round(d*target)+rng.randint(-2,2),d) for d in denominators]
            if len({Fraction(a,b) for a,b in pairs})==4:
                break
        pairs.sort(key=lambda x:Fraction(*x))
        rows = [f"{a} of {b}" for a,b in (pairs[3],pairs[0],pairs[1],pairs[2])]
        state = dict(format="accepted of submitted")
        prompts = (("Which team has the greatest acceptance percentage?", "Find the largest accepted share.",
                    "Which team has the smallest acceptance percentage?") if dev else
                   ("Which entry has the highest acceptance rate?", "Select the largest fraction accepted.",
                    "Which entry has the least success as a fraction of submissions?"))
        return state,rows,prompts
    if skill=="matching":
        zone,other = rng.sample(ascii_uppercase,2)
        serial = rng.randint(100,997)
        near = serial+rng.choice([-1,1])
        rows = [f"{z}-{s}" for z in (zone,other) for s in (serial,near)]
        state = dict(required_zone=zone,reference_number=serial,format="zone-number")
        prompts = (("Find the ticket matching both fields.", "Which ticket matches the full reference?",
                    "Within the required zone, find the ticket whose number differs from the reference.") if dev else
                   ("Find the badge with the required zone and reference number.",
                    "Select the badge matching both fields.",
                    "Which badge is in the required zone but does NOT have the reference number?"))
        return state,rows,prompts
    raise ValueError(skill)


def generate():
    datasets = dict(targeted=[],control=[],dev=[])
    seen = set()
    for dev,count in ((False,128),(True,32)):
        for skill in SKILLS:
            rng = random.Random(f"phase7-v1-{skill}-{dev}")
            # Randomize all four positions in balanced blocks across each skill.
            orders = []
            for _ in range(count//4):
                base = rng.sample(range(4),4)
                orders.extend(base[j:]+base[:j] for j in range(4))
            rng.shuffle(orders)
            for i,order in enumerate(orders):
                while True:
                    state,options,prompts = scenario(skill,rng,dev)
                    signature = json.dumps([state,sorted(options)],sort_keys=True)
                    if signature not in seen:
                        seen.add(signature)
                        break
                group = f"p7-{'dev' if dev else 'train'}-{skill}-{i:03}"
                choices = dict(zip(KEYS,[options[k] for k in order]))
                for arm in (("dev",) if dev else ("targeted","control")):
                    for j in range(2):
                        changed = j==1 and arm!="control"
                        text = prompts[2 if changed else j]
                        datasets[arm].append(dict(id=f"{group}-{arm}-{j}",group_id=group,
                            domain="phase7",skill=skill,split="dev" if dev else "train",
                            source="original_synthetic",revision="v1",label_origin="rule",
                            option_count=4,q_type="choice",state=state,
                            questions={"q":dict(type="choice",instructions=text,criteria=choices)},
                            expected={"q":KEYS[order.index(int(changed))]}))
    for arm,rows in datasets.items():
        random.Random("phase7-dev" if arm=="dev" else "phase7-train").shuffle(rows)
    return datasets
