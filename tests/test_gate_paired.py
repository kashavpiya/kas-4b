from collections import Counter
import pytest
from experiments.gate2.generators import gen_retrieval_catalog
from experiments.gate3.paired_pilot_bootstrap import _boot_cross, _boot_diff


def test_paired_ids():
    rows = [dict(id=i, a=i, b=i) for i in range(10)]
    assert _boot_diff(rows, "a", "b", 100) == (0, [0, 0])
    assert _boot_cross(rows, rows[::-1], "a", 100) == (10, 0, [0, 0])
    for invalid in (rows[:-1], rows + rows[:1]):
        with pytest.raises(ValueError):
            _boot_cross(rows, invalid, "a")


@pytest.mark.parametrize("policy", ["boundary", "balanced"])
def test_positions(policy):
    rows = gen_retrieval_catalog("dev", 500, 42, position_policy=policy)
    assert rows == gen_retrieval_catalog("dev", 500, 42, position_policy=policy)
    sizes = {r["option_count"] for r in rows}
    if policy == "boundary":
        assert sizes == {68, 69, 77}
    for n in sizes:
        counts = Counter(int(r["expected"]["match"][1:]) for r in rows if r["option_count"] == n)
        allowed = range(n) if policy == "balanced" else range(67, min(n, 69))
        assert set(counts) <= set(allowed)
        values = [counts[i] for i in allowed]
        assert max(values) - min(values) <= 1


def test_model_revision_does_not_overwrite_data_revision():
    from experiments.gate3.make_paired_pilot import build, REVISIONS
    for model, sha in REVISIONS.items():
        code = "".join(build(model)["cells"][1]["source"])
        assert f"MODEL_REVISION = {sha!r}" in code
        assert "\nREVISION =" not in code


def test_rotation_override_keeps_final_map():
    from experiments.gate3.core import build_eval_arms
    row = gen_retrieval_catalog("dev", 1, 42)[0]
    arms = [build_eval_arms(row, list("ABCD"), shift_override=i) for i in range(1, 4)]
    assert len({a["lp_idx"] for a in arms}) == 3
    assert all(a["exact_lastmap"] == arms[0]["exact_lastmap"] for a in arms)
    with pytest.raises(ValueError):
        build_eval_arms(row, list("ABCD"), shift_override=4)
