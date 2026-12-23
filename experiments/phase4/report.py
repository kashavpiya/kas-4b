"""Paired inference contrasts with calibration and synchronized timing."""
import json
import numpy as np

from experiments.gate4.design import read, digest, MODES
from experiments.phase3.report import interval, SEEDS
from experiments.phase4.prepare import OUT, HERE, SUBJECTS


def summarize(probs, gold, elapsed):
    assert np.isfinite(probs).all() and (probs>=0).all()
    assert np.allclose(probs.sum(axis=-1),1)
    assert np.isfinite(elapsed).all() and (elapsed>0).all()
    correct = (probs.argmax(axis=-1)==gold).astype(float)
    targets = np.eye(probs.shape[-1])[gold]
    confidence = probs.max(axis=-1)
    bins = np.minimum((confidence*10).astype(int),9)
    reliability = []
    ece = 0.
    for k in range(10):
        mask = bins==k
        count = int(mask.sum())
        if count:
            acc = float(correct[mask].mean())
            conf = float(confidence[mask].mean())
            reliability.append(dict(bin=k,count=count,accuracy=acc,confidence=conf))
            ece += count*abs(acc-conf)/correct.size
    p = (probs*targets).sum(axis=-1)
    return correct,dict(accuracy=float(correct.mean()),by_seed=correct.mean(axis=1).tolist(),
                        brier=float(((probs-targets)**2).sum(axis=-1).mean()),
                        nll=float(-np.log(np.maximum(p,1e-30)).mean()),
                        ece=ece,reliability=reliability,
                        p50_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)))


def main():
    rows = read(OUT/"rows.jsonl")
    assert digest(rows)==json.loads((HERE/"manifest.json").read_text())["rows_sha256"]
    assert [r["domain"] for r in rows]==[d for d in SUBJECTS for _ in range(16)]+["commonsense_qa"]*64
    gold = [list(r["questions"]["q"]["criteria"]).index(r["expected"]["q"]) for r in rows]
    results = {}
    for mode in MODES:
        records = [read(OUT/f"q35-{seed}-{mode}.jsonl") for seed in SEEDS]
        for run in records:
            assert [r["id"] for r in run]==[r["id"] for r in rows]
            assert [r["gold"] for r in run]==gold
        for group,sl in [("mmlu",slice(0,192)),("commonsense",slice(192,None))]:
            entry = results.setdefault(group,{}).setdefault(mode,{})
            y = np.tile(gold[sl],(3,1))
            scores = []
            for arm in ("once_lastmap","exact_lastmap"):
                def values(key):
                    return np.array([[r[arm][key] for r in run[sl]] for run in records])
                probs = values("probs")
                assert probs.shape[-1]==(4 if group=="mmlu" else 5)
                assert np.array_equal(probs.argmax(axis=-1),values("pred"))
                score,entry[arm] = summarize(probs,y,values("ms"))
                scores.append(score)
            delta = scores[1]-scores[0]
            entry["repeat_minus_once"] = dict(mean=float(delta.mean()),
                by_seed=delta.mean(axis=1).tolist(),repaired=int((delta>0).sum()),
                damaged=int((delta<0).sum()))
            if group=="mmlu":
                paired = delta.mean(axis=0).reshape(len(SUBJECTS),16)
                entry["repeat_minus_once"].update(ci95=interval(paired),
                    by_subject=dict(zip(SUBJECTS,paired.mean(axis=1).tolist())))
    (HERE/"results.json").write_text(json.dumps(dict(seeds=SEEDS,results=results),
                                                indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
