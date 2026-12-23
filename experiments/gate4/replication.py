"""Report paired effects for fixed questions across three independent training seeds."""
import hashlib
import json
import statistics as stats
from pathlib import Path
from experiments.gate3.paired_pilot_bootstrap import _paired_ci
from experiments.gate4.design import ROOT, MODES, SEED, cohorts, digest, read
from experiments.gate3.make_paired_pilot import REVISIONS

SEEDS = (2512,2513,2514)
METRICS = ("e","r","o","k","stale","pp_r","nll_e","nll_r")
BACKBONES = ("q3","q35")


def folder(name,seed):
    return ROOT / (("q35_" if name=="q35" else "")+f"seed{seed}")


def verify_run(name,seed,plan,groups):
    path = folder(name,seed)
    manifest = json.loads((path/"manifest.json").read_text())
    spec = plan[f"{name}-{seed}"]
    revision = REVISIONS["Qwen/Qwen3.5-4B" if name=="q35" else "Qwen/Qwen3-4B"]
    assert revision==manifest["revision"] and seed==manifest["seed"]
    assert manifest["train_order"]==spec["order"] and manifest["remapped"]==spec["remaps"]
    assert manifest["tokens"]==spec["tokens"] and manifest["exposures"]==592
    data,meta = {},{}
    for mode in MODES:
        d = path/mode
        train = json.loads((d/"train.json").read_text())
        assert len(train)==37 and sum(r["tokens"] for r in train)==manifest["tokens"]
        with (d/"adapters.safetensors").open("rb") as f:
            sha = hashlib.file_digest(f,"sha256").hexdigest()
        meta[mode] = dict(sha256=sha,training_seconds=round(sum(r["sec"] for r in train),2))
        data[mode] = {}
        for group,rows in groups.items():
            assert [len(rows),digest(rows)]==manifest["cohorts"][group]
            preds = read(d/(group+".jsonl"))
            assert [r["id"] for r in preds]==[r["id"] for r in rows]
            data[mode][group] = preds
    return data,meta


def effect(a,b):
    """a and b are seed-by-question arrays. Resample each question once across all seeds."""
    if len(a)!=3 or len(b)!=3 or len({len(x) for x in a+b})!=1:
        raise ValueError("Need three complete seed pairs")
    diffs = [[y-x for x,y in zip(first,second)] for first,second in zip(a,b)]
    per_seed = [stats.mean(values) for values in diffs]
    point,ci = _paired_ci([stats.mean(col) for col in zip(*diffs)],10000,SEED)
    return dict(mean_delta=point,question_ci95=ci,seed_sd=round(stats.stdev(per_seed),5),
                delta_by_seed=[round(x,5) for x in per_seed],
                followup_mean_delta=round(stats.mean(per_seed[1:]),5))


def main():
    plan = json.loads((ROOT/"phase2_design.json").read_text())
    groups = cohorts()
    data,meta = {},{}
    reference = {}
    for name in BACKBONES:
        for seed in SEEDS:
            pred,summary = verify_run(name,seed,plan,groups)
            data[name,seed] = pred
            meta[f"{name}-{seed}"]=summary
            for mode in MODES:
                for group,rows in pred[mode].items():
                    ids = [(r["id"],r["n"],r["gold"],r["old"]) for r in rows]
                    assert reference.setdefault(group,ids)==ids
    results = {}
    for group,items in groups.items():
        record = {"n":len(items)}
        results[group] = record
        for metric in METRICS:
            values = {}
            entry = {}
            record[metric] = entry
            for name in BACKBONES:
                entry[name] = {}
                for mode in MODES:
                    scores = [[r[metric] for r in data[name,seed][mode][group]] for seed in SEEDS]
                    values[name,mode] = scores
                    means = list(map(stats.mean,scores))
                    entry[name][mode] = dict(mean=round(stats.mean(means),5),
                                               by_seed=[round(x,5) for x in means])
                entry[name]["mixed_minus_exact"] = effect(*(values[name,m] for m in MODES))
            if metric in ("e","r"):
                entry["q35_minus_q3"] = {m:effect(*(values[name,m] for name in BACKBONES)) for m in MODES}
                print(group,metric,[(name,entry[name]["mixed_minus_exact"]["mean_delta"]) for name in BACKBONES])
    out = dict(seeds=SEEDS,primary="commonsense.e",keys=dict(e="exact repetition",r="remapped",k="preserved",o="once raw"),
               limitations="Question bootstrap conditional on three fitted seeds. Seed 2512 was the Qwen3 pilot. Architecture, parameter count and tokenizer differ. Tool proxy has no abstention.",
               checkpoints=meta,results=results)
    Path("experiments/gate4_replication.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
