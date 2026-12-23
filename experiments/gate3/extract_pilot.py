"""Extract a complete paired run from an executed Colab notebook."""
import json
import sys
from pathlib import Path


def extract(path):
    notebook = json.loads(path.read_text())
    output = "".join("".join(o.get("text", [])) for c in notebook["cells"] for o in c.get("outputs", []))
    marker = "=== PAIRED_PILOT_SUMMARY_JSON ==="
    if marker not in output:
        raise ValueError("Missing final summary")
    data, _ = json.JSONDecoder().raw_decode(output.rsplit(marker, 1)[1].lstrip())
    ids = [r["id"] for r in data["base_eval"]["per_item"]]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Missing or duplicate IDs")
    for arm in ("exact_qq", "mixed_pq"):
        if ids != [r["id"] for r in data[arm]["eval"]["per_item"]]:
            raise ValueError("Unmatched rows")
    return data


if __name__ == "__main__":
    data = extract(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("x") as f:
        print(json.dumps(data, indent=2), file=f)
