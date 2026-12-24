"""Mirror the private, pinned Phase 16 artifacts and verify each Hub object."""

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

ROOT = Path("work/phase16")
PIN = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
REPO = PIN["repo"]
REVISION = PIN["revision"]

ARCHIVE = ROOT / "archive"
CHECKPOINTS = PIN["checkpoints"]


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mirror(item):
    path = ARCHIVE / "private" / item.rfilename
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        src = hf_hub_download(
            REPO, item.rfilename, repo_type="dataset", revision=REVISION
        )
        tmp = path.with_suffix(path.suffix + ".partial")
        shutil.copyfile(src, tmp)
        tmp.replace(path)
    assert path.stat().st_size == item.size
    digest = checksum(path)
    if item.lfs:
        assert digest == item.lfs.sha256
    else:
        blob = b"blob " + str(item.size).encode() + b"\0" + path.read_bytes()
        assert hashlib.sha1(blob).hexdigest() == item.blob_id
    print(item.rfilename, flush=True)
    return {"path": item.rfilename, "bytes": item.size, "sha256": digest}


def main():
    info = HfApi().dataset_info(REPO, revision=REVISION, files_metadata=True)
    assert info.private and info.sha == REVISION
    files = {s.rfilename for s in info.siblings}
    for family, cursors in CHECKPOINTS.items():
        for cursor in cursors:
            for name in [
                "adapter_model.safetensors",
                "adapter_config.json",
                "scores.jsonl",
                "resume.pt",
            ]:
                assert f"{family}/{cursor}/{name}" in files
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(mirror, info.siblings))
    manifest = {
        "repo": REPO,
        "revision": REVISION,
        "checkpoints": CHECKPOINTS,
        "files": records,
    }
    assert {r["path"]: r for r in records} == {r["path"]: r for r in PIN["files"]}
    (ARCHIVE / "private-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print("Verified", len(records), sum(r["bytes"] for r in records))


if __name__ == "__main__":
    main()
