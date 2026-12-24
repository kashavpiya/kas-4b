"""Summarize the 96-item prompt comparison or regenerate it on MLX."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from experiments.phase16.calibrate import OUT, load_candidate, metrics, read


def regenerate(rows, indices, name):
    import mlx.core as mx

    from experiments.gate3.core import LAST_MAP_NOTE
    from kas_engine.prompts import alphabet, build_payload, messages_for, render

    model, tok = load_candidate(name)
    labels, codes = alphabet(tok)
    head = model.model.embed_tokens.weight[mx.array(codes[:4])]
    for mode in ["single", "note"] if name == "5k" else ["single"]:
        preds = []
        for i in indices:
            q = rows[i]["questions"]["q"]
            payload, _ = build_payload(
                {}, "choice", q["instructions"], q["criteria"], labels
            )
            msg = messages_for(payload, mode == "note")
            if mode == "note":
                msg[-1]["content"] += LAST_MAP_NOTE
            ids = tok.encode(render(tok, msg), add_special_tokens=False)
            logits = model.model(mx.array([ids]))[0, -1] @ head.T
            preds.append(mx.softmax(logits.astype(mx.float32)).tolist())
        (OUT / f"{name}-{mode}-96.json").write_text(json.dumps([indices, preds]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    rows = read(OUT / "extra/fresh.jsonl")
    assert len(rows) == 447
    idx = random.Random(1616).sample(range(len(rows)), 96)
    gold = np.array(["ABCD".index(rows[i]["expected"]["q"]) for i in idx])
    results = {}
    for name in ("v1", "5k"):
        if args.regenerate:
            regenerate(rows, idx, name)
        for mode in (
            ["repeat", "single", "note"] if name == "5k" else ["repeat", "single"]
        ):
            if mode == "repeat":
                p = np.array(
                    json.loads((OUT / "extra" / (name + ".json")).read_text())
                )[idx]
            else:
                saved, p = json.loads((OUT / f"{name}-{mode}-96.json").read_text())
                assert saved == idx
                p = np.array(p)
            assert p.shape == (96, 4)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-5)
            results[name + "_" + mode] = metrics(p, gold)
    dest = Path(__file__).with_name("prompt_results.json")
    if dest.exists():
        expected = json.loads(dest.read_text())
        for k, m in results.items():
            for metric, value in m.items():
                np.testing.assert_allclose(value, expected[k][metric], rtol=1e-5)
    else:
        dest.write_text(json.dumps(results, indent=2) + "\n")
    print(results)


if __name__ == "__main__":
    main()
