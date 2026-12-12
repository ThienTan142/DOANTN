"""One-shard-at-a-time, journaled Front conversion into one memmapped NPY.

The CLI requires reviewed data rights. Tests invoke the pure shard function
with synthetic Parquet only. Source Parquet is never deleted by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import psutil

from scripts.download_dataset import REVISION, require_rights, sha
from scripts.prepare_dataset import load_whitelist
from src.data.compact import select_raw137
from src.data.parquet_loader import iter_selected_tensors, scan_front_metadata

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = 4
LANDMARKS = 137


def _write_json_atomic(path: Path, obj: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".writing")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _slice_sha(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def process_shard(shard: Path, whitelist: dict[str, dict], output_root: Path,
                  *, dtype: str = "float32", revision: str = REVISION) -> dict:
    if dtype not in ("float32", "float16"):
        raise ValueError("supported storage dtypes: float32, float16")
    if not shard.is_file():
        raise FileNotFoundError(shard)
    output_root.mkdir(parents=True, exist_ok=True)
    folder = output_root / "shards"
    folder.mkdir(parents=True, exist_ok=True)
    stem = shard.stem
    final = folder / f"{stem}.{dtype}.npy"
    temp = folder / f"{stem}.{dtype}.writing.npy"
    plan_path = folder / f"{stem}.{dtype}.plan.json"
    progress_path = folder / f"{stem}.{dtype}.progress.jsonl"
    manifest = folder / f"{stem}.{dtype}.manifest.json"
    source_sha = sha(shard)
    selected = sorted(scan_front_metadata(shard, whitelist), key=lambda row: row["key"])
    cursor = 0
    for item in selected:
        item["frame_offset"] = cursor
        cursor += item["frames"]
    plan = {"source_shard": shard.name, "source_sha256": source_sha,
            "source_revision": revision, "mapping_sha256": sha(ROOT / "configs/keypoints.yaml"),
            "dtype": dtype, "total_frames": cursor, "samples": selected,
            "storage_contract": "RAW137_XYZ_CONF_V1"}
    if manifest.exists():
        recorded = json.loads(manifest.read_text(encoding="utf-8"))
        if any(recorded.get(k) != plan[k] for k in ("source_sha256", "source_revision", "mapping_sha256", "dtype", "total_frames", "samples")):
            raise ValueError("completed shard identity changed")
        if selected and (not final.exists() or sha(final) != recorded.get("npy_sha256")):
            raise IOError("completed shard failed file checksum")
        return {"status": "resumed_complete", "samples": len(selected), "frames": cursor,
                "bytes": final.stat().st_size if final.exists() else 0}
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("interrupted plan differs from current source/config")
    else:
        _write_json_atomic(plan_path, plan)
    if not selected:
        _write_json_atomic(manifest, {**plan, "npy_sha256": None, "sample_sha256": {}})
        return {"status": "complete_empty", "samples": 0, "frames": 0, "bytes": 0}

    required_bytes = cursor * LANDMARKS * CHANNELS * np.dtype(dtype).itemsize + 2**30
    free = shutil.disk_usage(folder).free
    if not temp.exists() and not final.exists() and free < required_bytes:
        raise OSError(f"storage gate: need {required_bytes / 2**30:.2f} GiB, free {free / 2**30:.2f} GiB")
    if not temp.exists() and not final.exists():
        array = np.lib.format.open_memmap(temp, mode="w+", dtype=dtype,
                                          shape=(cursor, LANDMARKS, CHANNELS))
        array.flush()
        del array
    target = temp if temp.exists() else final
    mm = np.load(target, mmap_mode="r+", allow_pickle=False)
    if mm.shape != (cursor, LANDMARKS, CHANNELS) or mm.dtype != np.dtype(dtype):
        raise ValueError("interrupted NPY shape/dtype mismatch")
    done = {}
    if progress_path.exists():
        journal = progress_path.read_bytes()
        complete = journal.rfind(b"\n") + 1
        # A power loss can leave only the final JSONL record torn. Reprocess
        # that sample after verifying every committed sample against the NPY.
        if complete != len(journal):
            with progress_path.open("r+b") as handle:
                handle.truncate(complete)
                handle.flush()
                os.fsync(handle.fileno())
        for line in journal[:complete].splitlines():
            record = json.loads(line.decode("utf-8"))
            if record["key"] in done:
                raise ValueError("duplicate progress key")
            done[record["key"]] = record["sha256"]
    offsets = {item["key"]: item for item in selected}
    if not set(done).issubset(offsets):
        raise ValueError("progress contains unknown key")
    for key, expected in done.items():
        item = offsets[key]
        view = mm[item["frame_offset"]:item["frame_offset"] + item["frames"]]
        if _slice_sha(view) != expected:
            raise IOError(f"interrupted output checksum mismatch: {key}")
        # A NumPy view keeps the underlying memmap/file handle alive on
        # Windows even after `del mm`; release it before the atomic rename.
        del view
    written = 0
    if psutil.virtual_memory().available < 512 * 2**20:
        raise MemoryError("RAM floor 512 MiB before Arrow tensor scan; journal preserved")
    for key, row in iter_selected_tensors(shard, set(offsets) - set(done)):
        if psutil.virtual_memory().available < 512 * 2**20:
            raise MemoryError("RAM floor 512 MiB during shard; journal preserved")
        if key in done:
            continue
        item = offsets[key]
        compact = select_raw137({name: np.asarray(value) for name, value in row.items()})
        if len(compact) != item["frames"]:
            raise ValueError(f"frame count mismatch: {key}")
        cast = compact.astype(dtype)
        if psutil.virtual_memory().available < 512 * 2**20:
            raise MemoryError("RAM floor 512 MiB before sample commit; journal preserved")
        if not np.array_equal(compact[:, :, 3] > 0, cast[:, :, 3] > 0):
            raise ValueError(f"storage dtype changes observed validity mask: {key}")
        position = item["frame_offset"]
        mm[position:position + len(cast)] = cast
        mm.flush()
        checksum = _slice_sha(mm[position:position + len(cast)])
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "sha256": checksum}, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        done[key] = checksum
        written += 1
        if written % 25 == 0:
            print(f"{shard.name}: {len(done)}/{len(selected)} samples", flush=True)
    del mm
    if len(done) != len(selected):
        raise ValueError(f"incomplete shard: {len(done)}/{len(selected)} samples")
    if temp.exists():
        os.replace(temp, final)
    reread = np.load(final, mmap_mode="r", allow_pickle=False)
    for key, item in offsets.items():
        view = reread[item["frame_offset"]:item["frame_offset"] + item["frames"]]
        if _slice_sha(view) != done[key]:
            raise IOError(f"final verification failed: {key}")
        del view
    del reread
    _write_json_atomic(manifest, {**plan, "npy_sha256": sha(final), "sample_sha256": done})
    return {"status": "complete", "samples": len(selected), "frames": cursor,
            "bytes": final.stat().st_size, "written_this_run": written}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, required=True)
    parser.add_argument("--rights-record", type=Path, required=True)
    parser.add_argument("--output-root", type=Path,
                        default=Path(os.environ.get("DOANTN_STORAGE_ROOT", ROOT / "data/processed")))
    parser.add_argument("--dtype", choices=("float32", "float16"), default="float32")
    parser.add_argument("--allow-fp16-experimental", action="store_true")
    parser.add_argument("--evict-owned-source", action="store_true",
                        help="delete only a pipeline-owned staging Parquet after verified compact output")
    parser.add_argument("--staging-root", type=Path,
                        default=Path(os.environ.get("DOANTN_STAGING_ROOT", ROOT / "data/raw/shards")))
    args = parser.parse_args()
    require_rights(args.rights_record)
    if args.dtype == "float16" and not args.allow_fp16_experimental:
        raise PermissionError("float16 requires an explicit real-data pilot decision")
    inventory = json.loads((ROOT / "configs/shard_inventory.json").read_text(encoding="utf-8"))
    expected = [entry for entry in inventory["shards"] if Path(entry["path"]).name == args.shard.name]
    if len(expected) != 1 or args.shard.stat().st_size != expected[0]["bytes"] or sha(args.shard) != expected[0]["sha256"]:
        raise IOError("source shard does not match pinned revision inventory")
    result = process_shard(args.shard, load_whitelist(ROOT / "data/splits"),
                           args.output_root, dtype=args.dtype)
    if args.evict_owned_source:
        source = args.shard.resolve()
        staging = args.staging_root.resolve()
        if not source.is_relative_to(staging):
            raise PermissionError("source is outside explicit staging root")
        marker = source.with_suffix(source.suffix + ".owned.json")
        if not marker.is_file():
            raise PermissionError("source has no pipeline ownership marker")
        ownership = json.loads(marker.read_text(encoding="utf-8"))
        if (ownership.get("created_by") != "DOANTN_SHARD_PIPELINE_V1" or
            ownership.get("source_revision") != REVISION or
            ownership.get("sha256") != sha(source)):
            raise PermissionError("staging source identity mismatch")
        final_manifest = (args.output_root / "shards" /
                          f"{source.stem}.{args.dtype}.manifest.json")
        if not final_manifest.is_file():
            raise IOError("compact output is not finalized")
        info = json.loads(final_manifest.read_text(encoding="utf-8"))
        if info["source_sha256"] != ownership["sha256"]:
            raise IOError("compact output source checksum mismatch")
        source.unlink()
        marker.unlink()
        result["pipeline_owned_staging_source_evicted"] = True
    print(json.dumps(result, ensure_ascii=False))
    control = ROOT / ".state/worker_control.json"
    if control.is_file() and json.loads(control.read_text(encoding="utf-8")).get("pause_data_after_shard"):
        # The manifest/NPY/source ownership transaction has already committed.
        # A supervisor can safely change transport/runtime before resuming.
        print("DATA_PAUSE_REQUESTED_AFTER_VERIFIED_COMMIT", flush=True)
        raise SystemExit(75)


if __name__ == "__main__":
    main()
