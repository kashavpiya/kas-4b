"""Summarize seed-averaged predictions and paired development contrasts."""
import json
import numpy as np

from experiments.phase15.design import checked,read,sha,OUT,HERE,ARMS,SEEDS,N


def interval(delta,subject=False):
    item = delta.mean(axis=0)
    rng = np.random.default_rng(2512)
    if subject:
        grid = item.reshape(16,8)
        a = rng.integers(16,size=(10000,16,1))
        b = rng.integers(8,size=(10000,16,8))
        draws = grid[a,b].mean(axis=(1,2))
    else:
        draws = rng.choice(item,size=(10000,len(item))).mean(axis=1)
    return np.quantile(draws,[.025,.975]).tolist()


def metrics(probs,labels,times):
    assert probs.shape[:2]==times.shape and probs.shape[1]==len(labels)
    assert np.isfinite(probs).all() and (probs>=0).all() and np.allclose(probs.sum(axis=-1),1)
    assert np.isfinite(times).all() and (times>0).all()
    truth = np.eye(probs.shape[-1])[labels]
    correct = (probs.argmax(axis=-1)==labels).astype(float)
    return correct,dict(accuracy=dict(mean=float(correct.mean()),by_run=correct.mean(axis=1).tolist()),
        brier=float(((probs-truth)**2).sum(axis=-1).mean()),
        nll=float(-np.log(np.maximum(1e-30,(probs*truth).sum(axis=-1))).mean()),
        mean_ms=float(times.mean()),p95_ms=float(np.percentile(times,95)))


def check_replay(name,lookup):
    if name.rsplit("-",1)[0] in ARMS[:-1]:
        arm,seed = name.rsplit("-",1)
        path = OUT.parent/"phase14"/f"{seed}-{arm}.jsonl"
        records = [r for r in read(path) if r["id"].endswith("-repeated-inline")]
        assert len(records)==128
        for rec in records:
            assert lookup[rec["id"].removesuffix("-repeated-inline")]["probs"]==rec["probs"]


def evaluate(rows):
    runs,hashes = {},{}
    for arm in ("v1","v1_q4",*ARMS):
        names = [arm] if arm.startswith("v1") else [f"{arm}-{s}" for s in SEEDS]
        runs[arm] = []
        for name in names:
            path = OUT/f"{name}.jsonl"
            hashes[name] = sha(path)
            records = read(path)
            lookup = {p["id"]:p for p in records}
            assert len(records)==len(lookup)==len(rows)
            check_replay(name,lookup)
            run = [lookup[r["id"]] for r in rows]
            for r,p in zip(rows,run):
                keys = list(r["questions"]["q"]["criteria"])
                assert len(keys)==len(p["probs"])
                assert keys.index(r["expected"]["q"])==p["gold"] and 0<p["tokens"]<=2048
            runs[arm].append(run)
    return runs,hashes


def main():
    rows = checked()
    runs,hashes = evaluate(rows)
    output = {}
    for panel,sl in (("commonsense",slice(0,N)),("mmlu",slice(N,None))):
        labels = np.array([list(r["questions"]["q"]["criteria"]).index(r["expected"]["q"]) for r in rows[sl]])
        if panel=="mmlu":
            subjects = json.loads((HERE.parent/"phase14/manifest.json").read_text())["subjects"]
            assert [r["domain"] for r in rows[sl]]==[s for s in subjects for _ in range(8)]
        summary,correct = {},{}
        for arm,group in runs.items():
            p = np.array([[x["probs"] for x in run[sl]] for run in group])
            t = np.array([[x["ms"] for x in run[sl]] for run in group])
            correct[arm],summary[arm] = metrics(p,labels,t)
        for arm in summary:
            for ref in ("v1","v1_q4"):
                if ref==arm:
                    continue
                delta = correct[arm]-correct[ref]
                summary[arm]["vs_"+ref] = dict(mean=float(delta.mean()),
                    by_run=delta.mean(axis=1).tolist(),ci95=interval(delta,panel=="mmlu"),
                    time_ratio=summary[arm]["mean_ms"]/summary[ref]["mean_ms"])
        output[panel] = summary
    primary = output["commonsense"]["targeted"]["vs_v1"]
    secondary = output["mmlu"]["targeted"]["vs_v1"]
    gates = dict(primary=primary["ci95"][0]>0,regression=secondary["mean"]>=-.02,
                 time=max(primary["time_ratio"],secondary["time_ratio"])<=1.25)
    rank = sorted(ARMS,key=lambda a:(-sum(p[a]["accuracy"]["mean"] for p in output.values()),
                                    sum(p[a]["mean_ms"] for p in output.values())))
    (HERE/"results.json").write_text(json.dumps(dict(seeds=SEEDS,results=output,gates=gates,
        qualify=all(gates.values()),ranking=rank,hashes=hashes),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
