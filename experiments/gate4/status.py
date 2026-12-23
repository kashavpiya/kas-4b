"""Read-only status for handoffs. Never starts or interrupts training."""
import json
import subprocess
from experiments.gate4.design import ROOT,MODES


def main():
    processes = subprocess.check_output(["ps","-axo","pid=,command="],text=True)
    active = [s.strip() for s in processes.splitlines()
              if s.split(maxsplit=2)[1].split("/")[-1].startswith("python")
              and any("-m experiments.gate4."+name in s for name in ("run","queue"))]
    print("Active processes:", *active, sep="\n")
    if not active:
        print("No matching Python worker or queue detected. Check logs before resuming.")
    for name in ("seed2512","seed2513","q35_seed2512","seed2514","q35_seed2513","q35_seed2514"):
        summary = []
        for mode in MODES:
            d = ROOT/name/mode
            if not (d/"adapters.safetensors").exists():
                summary.append("checkpoint" if (d/"resume.safetensors").exists() else "pending")
                continue
            n = sum(len(p.read_text().splitlines()) for p in d.glob("*.jsonl"))
            partial = sum(len(p.read_text().splitlines()) for p in d.glob("*.tmp"))
            summary.append(f"saved, {n}+{partial} partial /610")
        print(f"{name:15} exact {summary[0]} | mixed {summary[1]}")
    for log in sorted(ROOT.glob("*[234].log"), key=lambda p:p.stat().st_mtime)[-1:]:
        print(str(log), *log.read_text().splitlines()[-2:], sep="\n")
    report = ROOT.parent.parent/"experiments/gate4_replication.json"
    print("Final report:", "exists" if report.exists() else "pending")


if __name__=="__main__":
    main()
