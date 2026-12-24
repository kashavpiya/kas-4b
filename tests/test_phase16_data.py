from collections import Counter

from experiments.gate4.design import digest
from experiments.phase16.build import extra
from experiments.phase16.panel import panel


def test_phase16_panel():
    rows = panel()
    assert (
        digest(rows)
        == "93435114cbd88491004368baabeee654f3e1b65660201dffc66f90850bc893f7"
    )
    counts = Counter(r["domain"] for r in rows)
    assert len(counts) == 8 and set(counts.values()) == {336}
    for r in rows:
        options = r["questions"]["q"]["criteria"]
        assert r["expected"]["q"] in options
        assert len(set(options.values())) == len(options)


def test_phase16_generated_answers():
    for skill in ("code_execution", "arithmetic_symbolic", "rare_positive"):
        for r in extra(skill, 1000):
            gold = r["expected"]["answer"]
            state = r["state"]
            q = r["questions"]["answer"]
            assert len(q["criteria"]) == 4 and gold in q["criteria"]
            if skill == "code_execution":
                lines = state.splitlines()
                x = int(lines[0].split()[-1])
                for j in range(int(lines[1].split("(")[1].split(")")[0])):
                    x = (x + int(lines[2].split()[4]) + j) % 97
                assert x == int(gold)
            elif skill == "arithmetic_symbolic":
                assert (
                    int(gold)
                    == sum([state["units_per_box"]] * state["boxes"]) + state["loose"]
                )
            else:
                trait = q["instructions"].split()[-1][:-1]
                assert (
                    trait not in state
                    if gold == "Not mentioned"
                    else f"The {trait} was {gold}." in state
                )
