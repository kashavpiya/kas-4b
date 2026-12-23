"""Serial local queue with verified milestones and idempotent resume."""
import argparse
import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments.gate4.design import MODES, ROOT, read


def log(text):
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    with Path("PROGRESS.md").open("a") as f:
        print(f"- {stamp} · {text}", file=f)
    print(stamp, text, flush=True)


def done(folder):
    return all((folder/m/"adapters.safetensors").exists() and
               all((folder/m/(g+".jsonl")).exists() and len(read(folder/m/(g+".jsonl")))==n
                   for g,n in (("commonsense",200),("tool_proxy",100),("positions",214),("stress",96)))
               for m in MODES)


def main():
    import fcntl
    lock = (ROOT/"phase2.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-pid",type=int)
    args = parser.parse_args()
    while args.wait_pid:
        try:
            os.kill(args.wait_pid,0)
        except ProcessLookupError:
            break
        time.sleep(15)
    plan=json.loads((ROOT/"phase2_design.json").read_text())
    for seed,hybrid in [(2513,False),(2512,True),(2514,False),(2513,True),(2514,True)]:
        label = ("q35_" if hybrid else "")+f"seed{seed}"
        folder = ROOT/label
        if not done(folder):
            log(f"Running {label}. See work/gate4/{label}.log.")
            cmd=[sys.executable,"-u","-m","experiments.gate4.run","--seed",str(seed)]
            if hybrid:
                cmd.append("--q35")
            with (ROOT/(label+".log")).open("a") as out:
                job = subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT)
            if job.returncode or not done(folder):
                log(f"Stopped at {label}. Check its log before resuming.")
                raise RuntimeError(label)
        spec = plan[("q35-" if hybrid else "q3-")+str(seed)]
        manifest=json.loads((folder/"manifest.json").read_text())
        assert manifest["train_order"]==spec["order"] and manifest["tokens"]==spec["tokens"]
        assert manifest["remapped"]==spec["remaps"]
        results = [read(folder/m/"commonsense.jsonl") for m in MODES]
        log(f"{label} complete. CommonsenseQA exact-repeat correct {[sum(r['e'] for r in a) for a in results]}/200, remapped {[sum(r['r'] for r in a) for a in results]}/200. Order is exact training then mixed training.")
    subprocess.run([sys.executable,"-m","experiments.gate4.replication"],check=True)
    log("Phase 2 queue complete. See experiments/gate4_replication.json.")


if __name__=="__main__":
    main()
