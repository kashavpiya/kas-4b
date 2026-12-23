"""Matched choice diagnostics using fresh arithmetic expressions."""
import json
import random
from itertools import permutations
from pathlib import Path

from experiments.gate4.design import digest

HERE = Path(__file__).parent
OUT = Path("work/phase10")
OPS = ("+","-","*","/")
VIEWS = ("largest","supplied","smallest","noise","rotate","units","calculate","copy")
N = 24
KEYS = "ABCD"


def expression(value,op,rng):
    if op=="+":
        b = rng.randint(4,value-4)
        a = value-b
    elif op=="-":
        b = rng.randint(6,59)
        a = value+b
    elif op=="*":
        b = rng.choice([k for k in range(2,13) if value%k==0 and value//k<=15])
        a = value//b
    else:
        b = rng.randint(2,9)
        a = value*b
    return f"({a} {op} {b})"


def generate():
    rng = random.Random("kas-phase10-v1")
    rows = []
    pool = sorted({i*j for i in range(3,16) for j in range(2,13) if 15<=i*j<=99})
    sets = set()
    for i in range(N):
        while True:
            values = sorted(rng.sample(pool,4))
            if tuple(values) not in sets:
                sets.add(tuple(values))
                break
        # All four operations use the same values and option positions in a block.
    blocks = sorted(sets)
    rng.shuffle(blocks)
    orders = list(permutations(range(4)))
    rng.shuffle(orders)
    shifts = [1,2,3]*8
    while True:
        rng.shuffle(shifts)
        rotated = [(o.index(3)-s)%4 for o,s in zip(orders,shifts)]
        if all(rotated.count(k)==6 for k in range(4)):
            break
    for i,(block,order) in enumerate(zip(blocks,orders,strict=True)):
        values = [block[j] for j in order]
        for op_idx,op in enumerate(OPS):
            expr = [expression(v,op,rng) for v in values]
            group = f"p10-{op_idx}-{i}"
            for view in VIEWS:
                options = [f"{x} cm" for x in expr]
                text = "Which option represents the greatest length?"
                answer = values.index(max(values))
                if view=="supplied":
                    options = [f"{x} cm" for x in values]
                elif view=="smallest":
                    text = "Which option represents the smallest length?"
                    answer = values.index(min(values))
                elif view=="noise":
                    text = f"This sheet has catalog number {137+i}. "+text
                elif view=="rotate":
                    shift = shifts[i]
                    options = options[shift:]+options[:shift]
                    answer = (answer-shift)%4
                elif view=="units":
                    # Change the first displayed option to millimetres; keep its physical length.
                    j = 0
                    # Use the supplied-values view as the unit conversion reference.
                    options = [f"{x} cm" for x in values]
                    options[j] = f"{values[j]*10} mm"
                elif view in ("calculate","copy"):
                    # Use the first expression each time. Its rank and answer slot vary.
                    target = expr[0] if view=="calculate" else str(values[0])
                    text = f"Which length equals {target} cm?"
                    options = [f"{x} cm" for x in block]
                    answer = order[0]
                rows.append(dict(id=group+"-"+view,group_id=group,block=i,operation=op,
                    view=view,domain="phase10",skill="arithmetic",split="dev",state={},
                    source="original_synthetic",revision="v1",
                    questions={"q":dict(type="choice",instructions=text,
                                        criteria=dict(zip(KEYS,options)))},
                    expected={"q":KEYS[answer]}))
    rng.shuffle(rows)
    return rows


if __name__=="__main__":
    rows = generate()
    manifest = dict(blocks=N,operations=OPS,views=VIEWS,rows=len(rows),sha256=digest(rows))
    path = HERE/"manifest.json"
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise ValueError("Changed design")
    path.write_text(json.dumps(manifest,indent=2)+"\n")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"rows.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
