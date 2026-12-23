"""One observation per question, averaging all nonidentity cyclic rotations."""
import json
from pathlib import Path
from statistics import mean
from experiments.gate3.paired_pilot_bootstrap import _boot_diff


def report(files):
    groups = {}
    for shift, path in enumerate(files, 1):
        ids = set()
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = row["id"]
            if key in ids or row["n_opts"] != 5 or (row["target_idx_q"] - row["lp_idx"]) % 5 != shift:
                raise ValueError(f"Invalid rotation at {key}")
            ids.add(key)
            groups.setdefault(key, []).append(row)
    if len(files) != 4 or not groups or any(len(rows) != 4 for rows in groups.values()):
        raise ValueError("Incomplete sweep")
    scores = []
    for rows in groups.values():
        item = {}
        for arm, name in zip(("once_raw", "exact_lastmap", "rotated_lastmap", "keep_letters_lastmap"),
                             ("once", "exact", "remap", "keep")):
            correct = [r[arm]["correct"] for r in rows]
            if name in ("once", "exact") and len(set(correct)) != 1:
                raise ValueError("Inconsistent fixed controls")
            item[name] = mean(correct)
        item["stale"] = mean(r["rotated_lastmap"]["probs"][r["lp_idx"]] for r in rows)
        item["other_wrong"] = mean(
            sum(p for i, p in enumerate(r["rotated_lastmap"]["probs"])
                if i not in (r["target_idx_q"], r["lp_idx"])) / 3 for r in rows)
        scores.append(item)
    return dict(questions=len(scores), shifts=[1, 2, 3, 4],
                means={k: mean(r[k] for r in scores) for k in scores[0]},
                paired_delta_ci95={a+"-"+b: _boot_diff(scores, a, b)
                                   for a, b in (("keep", "remap"), ("keep", "exact"),
                                                ("exact", "once"), ("stale", "other_wrong"))})


if __name__ == "__main__":
    result = report([Path(f"work/external/p{i}.jsonl") for i in range(1, 5)])
    Path("experiments/kas_v1_csqa_rotations.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
