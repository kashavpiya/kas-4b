"""Write dev diagnostics separately from historical datasets."""
import json
from pathlib import Path
from experiments.gate2.generators import gen_retrieval_catalog, prompt_fingerprint


def main():
    dest = Path("work/gate2_v2")
    dest.mkdir(exist_ok=True, parents=True)
    seen = set()
    for policy, n in (("balanced", 2040), ("boundary", 96)):
        rows = gen_retrieval_catalog("dev", n, 2512, position_policy=policy)
        for row in rows:
            fp = prompt_fingerprint(row)
            if fp in seen:
                raise ValueError("duplicate prompt")
            seen.add(fp)
        if policy == "balanced":
            # First full shuffled bag per size, exactly one query per answer position.
            counts = {68: 0, 69: 0, 77: 0}
            with (dest / "position_sweep.jsonl").open("w") as out:
                for row in rows:
                    size = row["option_count"]
                    if size in counts and counts[size] < size:
                        print(json.dumps(row), file=out)
                        counts[size] += 1
            assert all(n == v for n, v in counts.items())
        (dest / f"{policy}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
