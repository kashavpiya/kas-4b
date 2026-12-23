"""Build the Gate 2 screening pilot dataset, manifest, and contamination audit."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from experiments.gate2.generators import REVISION, SKILL_PROPORTIONS, generate_split, prompt_fingerprint
from kas_engine.build_train_data import row_to_messages
from kas_engine.prompts import alphabet, build_payload, encode_prompt

SPLITS = {"train": 2000, "dev": 400, "cal": 200, "locked_eval": 400}
TOKEN_LIMITS = (1024, 2048, 3072)


def _norm_ngrams(text, n=6):
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < n:
        return set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def contamination_check(split_rows, mcq_path):
    """Screen exact prompt overlap and 6-gram question overlap against local When2Call eval."""
    if not mcq_path.exists():
        return {"checked": False, "reason": f"{mcq_path} not present"}
    eval_questions = set()
    eval_6grams = set()
    for line in mcq_path.read_text().splitlines():
        r = json.loads(line)
        q = r.get("question", "")
        eval_questions.add(q.lower().strip())
        eval_6grams |= _norm_ngrams(q, 6)

    exact_hits = 0
    ngram_hits = 0
    for split, rows in split_rows.items():
        for r in rows:
            q_text = json.dumps(r["state"], ensure_ascii=False).lower()
            if q_text.strip() in eval_questions:
                exact_hits += 1
            if _norm_ngrams(q_text, 6) & eval_6grams:
                ngram_hits += 1
    return {
        "checked": True,
        "reference": str(mcq_path),
        "exact_hits": exact_hits,
        "sixgram_hits": ngram_hits,
    }


def tokenizer_audit(split_rows, tok_dir, limits=TOKEN_LIMITS):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    labels, _ = alphabet(tok)
    out = {}
    for split, rows in split_rows.items():
        skipped = Counter()
        lengths_once = []
        lengths_repeat = []
        fit_stats = {str(lim): {"repeat_fit": 0, "once_fallback": 0, "over_limit": 0} for lim in limits}
        for r in rows:
            msgs = row_to_messages(r, labels, skipped)
            assert len(msgs) == 1, f"Row dropped or multi-emitted in {split}: {r['id']} -> {skipped}"
            q_name = next(iter(r["questions"]))
            q = r["questions"][q_name]
            payload, _ = build_payload(r["state"], q["type"], q["instructions"], q.get("criteria"), labels)
            ids_once, _ = encode_prompt(tok, payload, 100000, repeat=False)
            ids_rep, _ = encode_prompt(tok, payload, 100000, repeat=True)
            lengths_once.append(len(ids_once))
            lengths_repeat.append(len(ids_rep))
            for lim in limits:
                if len(ids_rep) <= lim:
                    fit_stats[str(lim)]["repeat_fit"] += 1
                elif len(ids_once) <= lim:
                    fit_stats[str(lim)]["once_fallback"] += 1
                else:
                    fit_stats[str(lim)]["over_limit"] += 1
        assert sum(skipped.values()) == 0, f"Silent drops in {split}: {skipped}"
        s_once = sorted(lengths_once)
        s_rep = sorted(lengths_repeat)
        out[split] = {
            "count": len(rows),
            "silent_drops": 0,
            "once_tokens": {"total": sum(s_once), "min": s_once[0], "p50": s_once[len(s_once) // 2], "p95": s_once[int(0.95 * (len(s_once) - 1))], "max": s_once[-1]},
            "repeat_tokens": {"total": sum(s_rep), "min": s_rep[0], "p50": s_rep[len(s_rep) // 2], "p95": s_rep[int(0.95 * (len(s_rep) - 1))], "max": s_rep[-1]},
            "fit_by_limit": fit_stats,
        }
    return out


def build(out_dir, seed=2512, mcq_path=Path("work/mcq.jsonl"), summary_path=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    split_rows = {}
    split_counts = {}
    fingerprints_by_split = {}
    groups_by_split = {}
    file_hashes = {}

    for split, total in SPLITS.items():
        rows, counts = generate_split(split, total, seed=seed)
        split_rows[split] = rows
        split_counts[split] = counts
        fingerprints_by_split[split] = {prompt_fingerprint(r) for r in rows}
        groups_by_split[split] = {r["group_id"] for r in rows}
        path = out_dir / f"{split}.jsonl"
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        path.write_text(payload)
        file_hashes[split] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    # Cross-split overlap checks.
    cross_group_overlap = {}
    cross_fp_overlap = {}
    names = list(SPLITS)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            cross_group_overlap[f"{a}_vs_{b}"] = len(groups_by_split[a] & groups_by_split[b])
            cross_fp_overlap[f"{a}_vs_{b}"] = len(fingerprints_by_split[a] & fingerprints_by_split[b])

    # Label distribution, option-count histogram, and rare-positive prevalence.
    stats = {}
    for split, rows in split_rows.items():
        q_types = Counter(r["q_type"] for r in rows)
        opt_hist = Counter(str(r["option_count"]) for r in rows)
        target_pos = Counter()
        rp_pos = 0
        rp_n = 0
        for r in rows:
            q_name = next(iter(r["questions"]))
            q = r["questions"][q_name]
            exp = r["expected"][q_name]
            if r["skill"] == "rare_positive":
                rp_n += 1
                rp_pos += int(bool(exp))
            if q["type"] == "choice":
                keys = list(q["criteria"])
                if len(keys) <= 5:
                    target_pos[str(keys.index(exp))] += 1
        stats[split] = {
            "total_rows": len(rows),
            "unique_groups": len(groups_by_split[split]),
            "unique_fingerprints": len(fingerprints_by_split[split]),
            "skill_counts": split_counts[split],
            "q_types": dict(q_types),
            "option_counts": dict(sorted(opt_hist.items(), key=lambda kv: int(kv[0]))),
            "choice_pos_hist_le5": dict(sorted(target_pos.items())),
            "rare_positive_prevalence": round(rp_pos / rp_n, 4) if rp_n else None,
            "sha256_prefix": file_hashes[split],
        }

    tok_audits = {}
    for name in ("Qwen3-4B", "Qwen3.5-4B"):
        tok_dir = Path("work") / name
        if (tok_dir / "tokenizer.json").exists():
            tok_audits[name] = tokenizer_audit(split_rows, tok_dir)

    manifest = {
        "revision": REVISION,
        "seed": seed,
        "skill_proportions": SKILL_PROPORTIONS,
        "label_origin": "synthetic_executable_only",
        "human_eval_note": (
            "Synthetic screening pilot only. Independent human-authored evaluation sources "
            "must be added before paper or production claims."
        ),
        "cross_split_group_overlap": cross_group_overlap,
        "cross_split_fingerprint_overlap": cross_fp_overlap,
        "contamination_vs_when2call": contamination_check(split_rows, mcq_path),
        "splits": stats,
        "token_audits": tok_audits,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if summary_path is not None:
        summary_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("work/gate2"))
    parser.add_argument("--seed", type=int, default=2512)
    parser.add_argument("--summary", type=Path, default=Path("experiments/gate2_manifest_2026-12-23.json"))
    args = parser.parse_args()
    m = build(args.out, seed=args.seed, summary_path=args.summary)
    print(json.dumps(m, indent=2))
