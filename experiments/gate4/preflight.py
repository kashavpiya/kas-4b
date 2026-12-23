"""Fail before fitting if either backbone sees different labels, rows or rotations."""
from collections import Counter
import json

from transformers import AutoTokenizer
from experiments.gate3.core import build_eval_arms
from experiments.gate4.design import ROOT, SEED, MODES, cohorts, digest, schedule
from kas_engine.prompts import alphabet, render

SEEDS = (2512,2513,2514)


def main():
    groups = cohorts()
    pilot = json.loads((ROOT/"seed2512/manifest.json").read_text())
    signature = {}
    baseline = None
    runs = {}
    for name,folder in [("q3","base"), ("q35","base35")]:
        tok = AutoTokenizer.from_pretrained(ROOT/folder)
        labels = alphabet(tok)[0]
        maps = []
        longest = 0
        for group,rows in groups.items():
            assert [len(rows),digest(rows)] == pilot["cohorts"][group]
            for row in rows:
                arms = build_eval_arms(row,labels,seed=SEED)
                maps.append((row["id"],arms["lp_idx"],arms["target_idx_q"],labels[:arms["n_opts"]]))
                for key in ("once_raw","exact_lastmap","rotated_lastmap","keep_letters_lastmap"):
                    longest = max(longest,len(tok.encode(render(tok,arms[key]),add_special_tokens=False)))
        assert longest<=2048
        for seed in SEEDS:
            order,arms = schedule(tok,labels,seed)
            counts = Counter(r['id'] for r in order)
            if baseline is None:
                baseline = counts
            assert counts == baseline
            spec = (digest(order),digest(maps),digest([s[1:] for s in arms["mixed_pq"]]))
            assert signature.setdefault(seed,spec) == spec
            if seed==SEED and name=="q3":
                assert pilot["arms"]=={m:digest(arms[m]) for m in MODES}
            runs[f"{name}-{seed}"] = dict(order=spec[0],maps=spec[1],sequence=spec[2],
                tokens=sum(len(s[0]) for s in arms["exact_qq"]),max_eval=longest,
                remaps=sum(s[3] for s in arms["mixed_pq"]))
            print(name,seed,longest,runs[f"{name}-{seed}"]["remaps"],flush=True)
    (ROOT/"phase2_design.json").write_text(json.dumps(runs,indent=2))


if __name__=="__main__":
    main()
