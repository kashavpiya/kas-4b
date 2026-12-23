import json
from pathlib import Path

import pytest

from experiments.gate4.design import digest
from experiments.phase7.generate import generate
from experiments.phase7.validate import solve, validate


def test_frozen_dataset_and_pair_balance():
    data = generate()
    validate(data)
    spec = json.loads(Path("experiments/phase7/manifest.json").read_text())
    for name,rows in data.items():
        assert digest(rows)==spec[name]["sha256"]


def test_solver_uses_displayed_order():
    for row in generate()["dev"]:
        q = row["questions"]["q"]
        keys = list(q["criteria"])
        values = list(q["criteria"].values())
        old = keys.index(solve(row))
        q["criteria"] = dict(zip(keys,values[1:]+values[:1]))
        assert solve(row)==keys[(old-1)%4]


def test_reject_swapped_label():
    data = generate()
    row = data["targeted"][0]
    row["expected"]["q"] = "B" if solve(row)=="A" else "A"
    with pytest.raises(AssertionError):
        validate(data)


def test_no_shared_scenarios_with_development():
    data = generate()
    def scenarios(rows):
        return {json.dumps([r["state"],sorted(r["questions"]["q"]["criteria"].values())],sort_keys=True)
                for r in rows}
    assert scenarios(data["targeted"])==scenarios(data["control"])
    assert scenarios(data["dev"]).isdisjoint(scenarios(data["control"]))
