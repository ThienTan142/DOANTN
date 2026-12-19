"""Download only public TriViS card/categories/four label CSVs at pinned revision."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "Haloroute/TriVis-MediaPipe"
REVISION = "6d96303ef5fc4689bc1da627b97a780b6827ae40"
FILES = ["README.md", "categories.json", "labels/Dataset_full_lab.csv",
         "labels/Dataset_full_real.csv", "labels/Vocabulary_full_lab.csv",
         "labels/Vocabulary_full_real.csv"]


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    expected_manifest = ROOT / "configs/source_manifest.json"
    expected = json.loads(expected_manifest.read_text(encoding="utf-8")) if expected_manifest.exists() else None
    if expected is not None and (expected.get("repo") != REPO or expected.get("revision") != REVISION):
        raise ValueError("source manifest repo/revision mismatch")
    expected_hashes = ({entry["path"].removeprefix("data/raw/"): entry["sha256"]
                        for entry in expected["files"]} if expected is not None else {})
    for name in FILES:
        target = raw / name
        if not target.exists():
            hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=raw)
        if not target.is_file():
            raise IOError(f"missing metadata file: {name}")
        digest = sha(target)
        if expected is not None and expected_hashes.get(name) != digest:
            raise IOError(f"pinned metadata checksum changed: {name}")
        print(f"Verified metadata {name} {digest[:12]}")
    print("No Parquet or RGB downloaded")


if __name__ == "__main__":
    main()
