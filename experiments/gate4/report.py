"""Question-paired estimates by cohort. No pooling of stress and balanced tasks."""
import json
from pathlib import Path

from experiments.gate3.paired_pilot_bootstrap import _boot_cross
from experiments.gate4.design import ROOT, SEED, MODES, read, cohorts, digest


def compare(exact, mixed):
    def identities(rows):
        return [(r["id"],r["n"],r["gold"],r["old"]) for r in rows]
    if identities(exact)!=identities(mixed):
        raise ValueError("Mismatched maps or questions")
    out = {"n":len(exact)}
    for k in ("e","r","o","k","stale","pp_r","nll_e","nll_r"):
        n, delta, ci = _boot_cross(mixed,exact,k)
        assert n == len(exact)
        out[k] = dict(exact_qq=round(sum(r[k] for r in exact)/n,5),
                      mixed_pq=round(sum(r[k] for r in mixed)/n,5),
                      delta=delta,ci95=ci)
    for k in ("e","r"):
        out[k].update(fixes=sum(a[k]<b[k] for a,b in zip(exact,mixed)),
                      harms=sum(a[k]>b[k] for a,b in zip(exact,mixed)))
    return out


def main():
    root = ROOT / f"seed{SEED}"
    manifest = json.loads((root/"manifest.json").read_text())
    results = {}
    for name, rows in cohorts().items():
        assert manifest["cohorts"][name] == [len(rows), digest(rows)]
        arms = [read(root/m/(name+".jsonl")) for m in MODES]
        assert [r["id"] for r in arms[0]]==[r["id"] for r in rows]
        results[name] = compare(*arms)
        print(name,results[name]["e"],results[name]["r"])
    summary = dict(primary="commonsense.e", keys=dict(e="exact repeat",r="remapped",k="preserved letters",
                   o="once raw",stale="predicted former gold label under remapping",pp_r="probability of former label"),
                   interval="Paired percentile bootstrap, 10000 resamples by question, single training seed",
                   manifest=manifest, results=results)
    Path("experiments/gate4_transfer.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    main()
