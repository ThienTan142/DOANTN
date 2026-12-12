"""Pinned shard inventory and gated, resumable local download.

No shard is fetched without --execute and a locally reviewed rights record.
The script never downloads RGB and never deletes source shards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "Haloroute/TriVis-MediaPipe"
REVISION = "6d96303ef5fc4689bc1da627b97a780b6827ae40"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory() -> list[dict]:
    files = HfApi().list_repo_tree(REPO, repo_type="dataset", revision=REVISION,
                                   recursive=True, expand=True)
    return [{"path": item.path, "bytes": item.size, "sha256": item.lfs.sha256}
            for item in files if item.path.endswith(".parquet") and item.lfs]


def pinned_inventory() -> list[dict]:
    """Use the already audited revision/size/SHA list during shard downloads."""
    path = ROOT / "configs/shard_inventory.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("repo") != REPO or record.get("revision") != REVISION:
        raise ValueError("local shard inventory identity differs from pinned source")
    shards = record.get("shards")
    if not isinstance(shards, list) or len(shards) != 169 or any(
        not isinstance(item.get("path"), str) or
        not isinstance(item.get("bytes"), int) or item["bytes"] <= 0 or
        not isinstance(item.get("sha256"), str) or len(item["sha256"]) != 64
        for item in shards
    ):
        raise ValueError("local shard inventory is incomplete")
    return shards


def require_rights(path: Path | None) -> None:
    if path is None or not path.is_file():
        raise PermissionError("A reviewed rights record is required before Parquet download")
    record = json.loads(path.read_text(encoding="utf-8"))
    if not (record.get("confirmed") is True and record.get("source_url") and
            record.get("permission_scope") and record.get("reviewed_by")):
        raise PermissionError("rights record needs confirmed, source_url, permission_scope, reviewed_by")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--rights-record", type=Path)
    parser.add_argument("--output-root", type=Path,
                        default=Path(os.environ.get("DOANTN_STAGING_ROOT", ROOT / "data/raw/shards")))
    parser.add_argument("--max-shards", type=int, default=1,
                        help="Per-invocation cap; default one shard to contain storage risk")
    parser.add_argument("--shard-path", type=str,
                        help="process exactly this path from the pinned inventory")
    parser.add_argument("--storage-dtype", choices=("float32", "float16"), default="float32")
    args = parser.parse_args()
    # A per-shard live tree request caused an avoidable network stall after
    # shard 18. The immutable pinned inventory is sufficient for downloads;
    # a metadata-only invocation can still refresh the upstream listing.
    all_shards = pinned_inventory() if args.execute else inventory()
    shards = all_shards
    if args.shard_path is not None:
        shards = [item for item in shards if item["path"] == args.shard_path]
        if len(shards) != 1:
            raise ValueError("shard-path not found uniquely in pinned revision")
    record = {"repo": REPO, "revision": REVISION, "shards": all_shards,
              "total_bytes": sum(item["bytes"] for item in all_shards)}
    if not args.execute:
        (ROOT / "data/raw/SHARD_INVENTORY.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Inventory: {len(all_shards)} Parquet shards; {record['total_bytes'] / 2**30:.2f} GiB")
    if not args.execute:
        print("Metadata inventory only; no Parquet downloaded")
        return
    require_rights(args.rights_record)
    if args.max_shards < 1:
        raise ValueError("max-shards must be positive")
    args.output_root.mkdir(parents=True, exist_ok=True)
    processed_root = Path(os.environ.get("DOANTN_STORAGE_ROOT", ROOT / "data/processed"))
    completed_outputs = {}
    mapping_sha = sha(ROOT / "configs/keypoints.yaml")
    manifest_paths = (([processed_root / "shards" /
                        f"{Path(args.shard_path).stem}.{args.storage_dtype}.manifest.json"])
                      if args.shard_path is not None else
                      (processed_root / "shards").glob("*.manifest.json"))
    for path in manifest_paths:
        if not path.is_file():
            continue
        info = json.loads(path.read_text(encoding="utf-8"))
        if (info.get("source_revision") == REVISION and
            info.get("mapping_sha256") == mapping_sha and
            info.get("dtype") == args.storage_dtype):
            npy = path.with_name(path.name.replace(".manifest.json", ".npy"))
            if info["samples"] and (not npy.is_file() or sha(npy) != info.get("npy_sha256")):
                raise IOError(f"completed compact output failed checksum: {npy}")
            completed_outputs[(info["source_shard"], info["source_sha256"])] = True
    completed = 0
    for item in shards:
        if completed_outputs.get((Path(item["path"]).name, item["sha256"])):
            continue
        target = args.output_root / item["path"]
        if target.exists():
            if target.stat().st_size != item["bytes"] or sha(target) != item["sha256"]:
                raise IOError(f"existing shard failed checksum: {target}")
            continue
        if completed >= args.max_shards:
            break
        free = shutil.disk_usage(args.output_root).free
        needed = item["bytes"] * 2 + 2**30
        if free < needed:
            raise OSError(f"disk gate: need {needed/2**30:.2f} GiB, free {free/2**30:.2f} GiB")
        downloaded = Path(hf_hub_download(REPO, item["path"], repo_type="dataset",
                                          revision=REVISION, local_dir=args.output_root))
        if downloaded != target or target.stat().st_size != item["bytes"] or sha(target) != item["sha256"]:
            raise IOError(f"download verification failed: {target}")
        marker = target.with_suffix(target.suffix + ".owned.json")
        marker.write_text(json.dumps({"created_by": "DOANTN_SHARD_PIPELINE_V1",
                                      "source_revision": REVISION,
                                      "sha256": item["sha256"],
                                      "relative_path": item["path"]}, indent=2), encoding="utf-8")
        completed += 1
        print(f"Verified shard {completed}: {item['path']}", flush=True)


if __name__ == "__main__":
    main()
