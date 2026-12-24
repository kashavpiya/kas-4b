"""Stage only tokenized train and development inputs in a private repository."""

import hashlib
import json

from huggingface_hub import HfApi
from transformers import AutoTokenizer

from experiments.phase16.build import ROOT
from experiments.phase16.panel import panel
from kas_engine.prompts import alphabet, build_payload, messages_for, render

REPO = "kpiya/kas-v2-phase16-private"

if __name__ == "__main__":
    api = HfApi(token=True)
    assert api.dataset_info(REPO).private
    tok = AutoTokenizer.from_pretrained("work/gate4/base")
    labels, codes = alphabet(tok)
    meta = json.loads((ROOT / "manifest.json").read_text())
    assert codes == meta["codes"]
    assert (
        hashlib.sha256((ROOT / "train.jsonl").read_bytes()).hexdigest() == meta["train"]
    )
    with (ROOT / "dev.jsonl").open("w") as f:
        for row, line in zip(
            panel(), (ROOT / "baseline.jsonl").read_text().splitlines(), strict=True
        ):
            rid, gold, probs = json.loads(line)
            q = row["questions"]["q"]
            payload, keys = build_payload(
                row["state"], "choice", q["instructions"], q["criteria"], labels
            )
            assert row["id"] == rid and keys[gold] == row["expected"]["q"]
            ids = tok.encode(
                render(tok, messages_for(payload, True)), add_special_tokens=False
            )
            print(
                json.dumps(
                    [ids, gold, len(keys), int(probs.index(max(probs)) == gold)]
                ),
                file=f,
            )
    info = api.upload_folder(
        repo_id=REPO,
        repo_type="dataset",
        folder_path=ROOT,
        allow_patterns=["train.jsonl", "dev.jsonl", "manifest.json"],
    )
    (ROOT / "revision").write_text(info.oid)
    print(info.oid)
