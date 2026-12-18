"""Fetch a pinned Diffusers snapshot or verify it offline. Large files use SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT.parent / 'productguard-workspace' / 'models'
LOCK = json.loads((ROOT/'configs/models.lock.json').read_text(encoding='utf-8'))


def matches(path, meta):
    if not path.is_file() or path.stat().st_size != meta["size"]:
        return False
    if "sha256" in meta:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == meta["sha256"]
    header = f"blob {meta['size']}\0".encode()
    return hashlib.sha1(header + path.read_bytes()).hexdigest() == meta["git_blob"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=LOCK)
    parser.add_argument("--download", action="store_true", help="Download missing files from the official Hub")
    args = parser.parse_args()
    cfg = LOCK[args.model]
    dest = MODELS / cfg["repo_id"].split("/")[-1]
    files = cfg["files"]
    total = sum(m["size"] for m in files.values())
    print(cfg["repo_id"], cfg["revision"], total, "bytes")
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=cfg["repo_id"], revision=cfg["revision"], local_dir=dest,
            allow_patterns=list(files), max_workers=3, endpoint="https://huggingface.co",
            token=True if args.model=="fill" else False,
        )
    bad = [name for name,meta in files.items() if not matches(dest / name,meta)]
    if bad:
        raise SystemExit(f"{len(bad)} missing or invalid files: {', '.join(bad)}")
    print(f"Verified {len(files)} files in {dest}")


if __name__ == "__main__":
    main()
