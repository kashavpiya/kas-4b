"""Phase 3: Build training data for kas0/kas-4b fine-tuning.

Sources: unselected rows from already-normalized benchmark files.
Contamination rule: any row whose id appears in the suite's group_id
set is excluded — guaranteed by comparing against both selected-rows
and added-rows from the rebuilt suite artifacts.

Output:
  work/train/train.jsonl      — (messages, meta) pairs for SFT
  work/train/blocklist.json   — suite group_ids used as contamination filter
  work/train/stats.json       — per-benchmark sampling counts
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
from collections import Counter

if __package__:
    from .prompts import alphabet, build_payload, messages_for
else:  # Direct script invocation
    from prompts import alphabet, build_payload, messages_for


def read_jsonl(path):
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


# ── Paths ──────────────────────────────────────────────────────────────────

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NORM_DIR = os.path.join(ROOT, "work", "artifacts", "benchmark-suite", "normalized")
SUITE_V1 = os.path.join(ROOT, "work", "artifacts", "benchmark-suite",
                         "release-v1-rebuilt", "selected-rows.jsonl")
SUITE_V2_GZ = os.path.join(ROOT, "work", "artifacts", "benchmark-suite",
                             "release-v2-rebuilt", "added-rows.jsonl.gz")
OUT_DIR = os.path.join(ROOT, "work", "train")
SEED = 0xA55


# ── Sampling targets ────────────────────────────────────────────────────────
# (filename_stem, max_rows)
TARGETS: list[tuple[str, int]] = [
    ("RouterBench-0shot",          2000),
    ("BPoMP-original-limerick",    1500),
    ("SGD-service-given-intent",   1500),
    ("Amazon-ESCI",                1500),
    ("RouterBench-5shot",           500),
    ("Habermas-consensus",          800),
    ("CLadder",                     800),
    ("GSM8K-4choice",               800),
    ("ChessBench-legal-move",       500),
    ("ACOS-category-sentiment",     600),
    ("CFColor-preference",          500),
    ("ForecastBench-binary",        500),
    ("CRUXEval-output-choice",      400),
    ("BRIGHT-retrieval",            300),
    ("ToolRet-retrieval",           300),
    ("POP909-chord-pitch-class",    200),
]

# ── Label helpers ───────────────────────────────────────────────────────────

def row_to_messages(row, labels, skipped):
    results = []
    for key, question in row.get("questions", {}).items():
        target = row.get("expected", {}).get(key)
        kind = question.get("type", "choice")
        if target is None:
            skipped["missing_target"] += 1
            continue
        if kind not in ("choice", "noul"):
            skipped["unsupported_type"] += 1
            continue
        if kind == "noul" and isinstance(target, bool):
            target = str(target).lower()
        try:
            payload, keys = build_payload(row.get("state"), kind, question.get("instructions", ""),
                                          question.get("criteria"), labels)
        except ValueError:
            skipped["invalid_option_count"] += 1
            continue
        if target not in keys:
            skipped["invalid_target"] += 1
            continue
        label = labels[keys.index(target)]
        messages = messages_for(payload)
        messages.append({"role": "assistant", "content": label})
        results.append((messages, label, key, len(keys)))
    return results


# ── Main ────────────────────────────────────────────────────────────────────

def build_blocklist() -> set[str]:
    ids: set[str] = set()
    for r in read_jsonl(SUITE_V1):
        ids.add(r["_evaluation"]["group_id"])
    with gzip.open(SUITE_V2_GZ, "rt") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(json.loads(line)["_evaluation"]["group_id"])
    return ids


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    args = parser.parse_args()
    labels, _ = alphabet(AutoTokenizer.from_pretrained(args.tokenizer))
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(SEED)

    print("Building contamination blocklist …", flush=True)
    blocklist = build_blocklist()
    print(f"  {len(blocklist):,} suite group_ids in blocklist", flush=True)

    # Save blocklist
    bl_path = os.path.join(OUT_DIR, "blocklist.json")
    with open(bl_path, "w") as f:
        json.dump(sorted(blocklist), f)
    print(f"  Saved {bl_path}", flush=True)

    stats: dict[str, dict] = {}
    train_rows: list[dict] = []

    for stem, target in TARGETS:
        fname = f"{stem}.jsonl"
        path = os.path.join(NORM_DIR, fname)
        if not os.path.exists(path):
            print(f"  SKIP {fname} (not found)", flush=True)
            continue

        skipped = Counter()
        pool: list[dict] = []
        skipped_blocked = 0
        skipped_no_answer = 0
        for r in read_jsonl(path):
            if r["id"] in blocklist:
                skipped_blocked += 1
                continue
            tuples = row_to_messages(r, labels, skipped)
            if not tuples:
                skipped_no_answer += 1
                continue
            # Flatten multi-question rows — each question becomes one training ex
            for messages, label, qk, count in tuples:
                pool.append({
                    "messages": messages,
                    "meta": {
                        "source_id": r["id"],
                        "question_key": qk,
                        "benchmark": stem,
                        "answer_label": label,
                        "n_options": count,
                    },
                })

        rng.shuffle(pool)
        sampled = pool[:target]
        train_rows.extend(sampled)

        stats[stem] = {
            "pool_size": len(pool),
            "skipped_questions": dict(skipped),
            "label_counts": dict(Counter(x["meta"]["answer_label"] for x in sampled)),
            "target": target,
            "sampled": len(sampled),
            "skipped_blocked": skipped_blocked,
            "skipped_no_answer": skipped_no_answer,
        }
        print(f"  {stem}: pool={len(pool):,}  sampled={len(sampled):,}", flush=True)

    # Shuffle final list
    rng.shuffle(train_rows)

    # Write train.jsonl
    out_path = os.path.join(OUT_DIR, "train.jsonl")
    with open(out_path, "w") as f:
        for row in train_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Write stats
    stats_path = os.path.join(OUT_DIR, "stats.json")
    total = sum(s["sampled"] for s in stats.values())
    with open(stats_path, "w") as f:
        json.dump({"tokenizer": args.tokenizer, "total": total, "seed": SEED, "benchmarks": stats}, f, indent=2)

    print(f"\nDone. {total:,} training rows → {out_path}", flush=True)
    print(f"Stats → {stats_path}", flush=True)

    opt_counts = Counter(row["meta"]["n_options"] for row in train_rows)
    print("\nOption count distribution:")
    for k in sorted(opt_counts):
        pct = 100 * opt_counts[k] / total
        print(f"  {k} options: {opt_counts[k]:5,}  ({pct:.1f}%)")


if __name__ == "__main__":
    main()
