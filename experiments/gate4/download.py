"""Fetch only pinned Qwen weights and tokenizer, checking each LFS digest."""
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request

from experiments.gate3.make_paired_pilot import REVISIONS

MODEL = "Qwen/Qwen3-4B"
REV = REVISIONS[MODEL]
BASE = Path("work/gate4/base")


def main():
    import argparse
    global MODEL, BASE, REV
    parser = argparse.ArgumentParser()
    parser.add_argument("--q35",action="store_true")
    if parser.parse_args().q35:
        MODEL = "Qwen/Qwen3.5-4B"
        REV = REVISIONS[MODEL]
        BASE = BASE.with_name("base35")
    BASE.mkdir(exist_ok=True, parents=True)
    meta = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true"))
    assert meta["sha"] == REV
    for item in meta["siblings"]:
        name = item["rfilename"]
        if "/" in name or not name.endswith((".json", ".safetensors", ".txt", ".jinja", "LICENSE")):
            continue
        p = BASE / name
        if not p.exists():
            tmp = p.with_suffix(p.suffix + ".tmp")
            subprocess.run(["curl","-fsSL","--retry","4",f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}", "-o", str(tmp)],check=True)
            tmp.rename(p)
        assert p.stat().st_size == item["size"]
        if "lfs" in item:
            with p.open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == item["lfs"]["sha256"]
        print(name, p.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
