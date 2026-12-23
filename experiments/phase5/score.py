"""Run only the two matched formats on Qwen3.5."""
import fcntl
import json
from pathlib import Path

import mlx.core as mx

from experiments.phase4.score import ARMS, check_match
from experiments.gate4.design import read, digest
from experiments.phase3.score import evaluate
from experiments.phase5.prepare import OUT, HERE



def main():
    with (OUT/"eval.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = read(OUT/"rows.jsonl")
        assert digest(rows)==json.loads((HERE/"manifest.json").read_text())["rows_sha256"]
        for row in rows:
            check_match(row)
        report = json.loads(Path("experiments/gate4_replication.json").read_text())
        mx.set_cache_limit(1<<30)
        evaluate("q35",rows,report,arms=ARMS,out=OUT)


if __name__=="__main__":
    main()
