from types import SimpleNamespace
import pytest
from experiments.phase16.budget import allowance, check_queue, CHECKS


def test_total_budget():
    cfg = dict(limit_cents=5000, reserve_cents=500, committed_cents=0,
               flavor="l4x1", pilot_minutes=30)
    assert allowance(cfg, 80, pilot=True) == (30, 42)
    cfg["committed_cents"] = 42
    minutes, cost = allowance(cfg, 80, pilot=False)
    assert minutes == 3342
    assert cost + 42 + 500 <= 5000
    cfg["committed_cents"] += cost
    for pilot in (True, False):
        with pytest.raises(ValueError):
            allowance(cfg, 80, pilot=pilot)
    assert CHECKS == (1000, 5000, 12700, 25000, 35000, 50000)


def test_no_duplicate():
    status = SimpleNamespace(stage="RUNNING")
    api = SimpleNamespace(whoami=lambda: {"name": "test"},
                          list_jobs=lambda namespace: [SimpleNamespace(status=status)])
    for status.stage in ("RUNNING", "PENDING", "UNKNOWN"):
        with pytest.raises(RuntimeError):
            check_queue(api)
    status.stage = "COMPLETED"
    assert check_queue(api) == 1
