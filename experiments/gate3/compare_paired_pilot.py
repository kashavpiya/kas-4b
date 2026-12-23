"""Pretty-print paired comparison from a Gate 3 `exact_qq` vs `mixed_pq` pilot JSON."""
import json
import sys
from pathlib import Path


def report(path):
    d = json.loads(Path(path).read_text())
    print(f"Model: {d['model_id']} @ {d['revision'][:12]} | train_pool={d['train_pool']} | epochs={d['epochs']}")
    for tag in ("exact_qq", "mixed_pq"):
        if tag in d:
            t = d[tag]["train"]
            print(f"  TRAIN {tag:10s}: {t['steps']} steps, {t['tokens']} tok, {t['seconds']}s ({t['tok_per_s']} tok/s), "
                  f"pq={t['pq_exposures']}, peak={t['peak_alloc_GiB']} GiB, loss {t['first_loss']} -> {t['last_loss']}")
    print("\nMatched eligible-choice subset:")
    print(f"{'checkpoint':14s} {'n':>4s} {'once':>8s} {'exact':>8s} {'rotated':>8s} {'keep':>8s} {'rot-ex':>8s} {'P(Lq)rot':>9s} {'P(Lp)rot':>9s} {'#Lp_rot':>8s}")
    for tag, key in [("base", "base_eval"), ("exact_qq", "exact_qq"), ("mixed_pq", "mixed_pq")]:
        if key not in d:
            continue
        ev = d[key] if tag == "base" else d[key]["eval"]
        ma = ev["matched_acc"]
        rot = ev["arms"]["rotated_lastmap"]
        rot_ex = ma["rotated_lastmap"] - ma["exact_lastmap"]
        print(f"{tag:14s} {ev['matched_n']:4d} {100*ma['once_raw']:7.1f}% {100*ma['exact_lastmap']:7.1f}% "
              f"{100*ma['rotated_lastmap']:7.1f}% {100*ma['keep_letters_lastmap']:7.1f}% {100*rot_ex:+7.1f}% "
              f"{rot['mean_p_Lq']:9.4f} {rot['mean_p_Lp']:9.4f} {rot['argmax_Lp']:8d}")
    print("\nExact-lastmap per skill:")
    skills = sorted(d["base_eval"]["arms"]["exact_lastmap"]["by_skill"])
    for sk in skills:
        parts = []
        for tag, key in [("base", "base_eval"), ("exact_qq", "exact_qq"), ("mixed_pq", "mixed_pq")]:
            if key not in d:
                continue
            ev = d[key] if tag == "base" else d[key]["eval"]
            st = ev["arms"]["exact_lastmap"]["by_skill"][sk]
            parts.append(f"{tag}={st['correct']}/{st['n']}")
        print(f"  {sk:20s}: " + "  ".join(parts))


if __name__ == "__main__":
    report(sys.argv[1])
