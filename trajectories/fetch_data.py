"""Downloads the pinned trajectory shards and checks each file's SHA-256 against
data/manifest.json, which records it on the first download.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifest.json"

# (dataset, revision, file)
# Shard 00000 holds the data of every reported experiment. Shard 00001 is for pilots only, so no
# design decision was made by looking at the data an experiment reports on.
FILES = [
    ("nebius/SWE-agent-trajectories", "68195a1450865274106246d0d0296a1d6807b88e",
     "data/train-00000-of-00012.parquet"),
    ("nebius/SWE-agent-trajectories", "68195a1450865274106246d0d0296a1d6807b88e",
     "data/train-00001-of-00012.parquet"),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def local_dir(repo: str, rev: str) -> Path:
    return RAW / repo.replace("/", "__") / rev[:12]


def local_path(repo: str, rev: str, name: str) -> Path:
    return local_dir(repo, rev) / name


def main() -> None:
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"files": []}
    known = {(e["dataset"], e["revision"], e["file"]): e for e in manifest["files"]}
    for repo, rev, name in FILES:
        dest = local_path(repo, rev, name)
        if not dest.exists():
            got = hf_hub_download(repo, name, repo_type="dataset", revision=rev,
                                  local_dir=local_dir(repo, rev))
            assert Path(got).resolve() == dest.resolve(), (got, dest)
        digest = sha256(dest)
        entry = known.get((repo, rev, name))
        if entry is None:
            known[(repo, rev, name)] = {"dataset": repo, "revision": rev, "file": name,
                                        "sha256": digest, "bytes": dest.stat().st_size}
            print(f"recorded  {name}  {digest[:16]}")
        elif entry["sha256"] != digest:
            raise SystemExit(f"checksum mismatch for {name}: {digest} != {entry['sha256']}")
        else:
            print(f"verified  {name}  {digest[:16]}")
    manifest["files"] = sorted(known.values(), key=lambda e: (e["dataset"], e["file"]))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
