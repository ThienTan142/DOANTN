"""M3-only recovery and synchronous epoch backup; no model or numerical changes."""
import builtins
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import time
from uuid import uuid4
import zipfile

from src.utils.cloud_package import file_sha, safe_member


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".writing")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def _history(content):
    rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    epochs = [int(row["epoch"]) for row in rows]
    if not epochs or epochs != list(range(1, epochs[-1] + 1)) or epochs[-1] > 50:
        raise ValueError("non-contiguous history or registered budget exceeded")
    return epochs[-1]


def inspect_recovery(source, expected_sha):
    """Stream-verify archive/member SHA and CRC before trusting any recovery content."""
    source = Path(source)
    if file_sha(source) != expected_sha:
        raise ValueError("recovery archive checksum mismatch")
    with zipfile.ZipFile(source) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate recovery names")
        manifest = json.loads(z.read("RECOVERY_MANIFEST.json"))
        if manifest.get("schema") != 1 or manifest.get("test_used") is not False:
            raise ValueError("unverified recovery schema/test exclusion")
        records = manifest["files"]
        if set(names) != set(records) | {"RECOVERY_MANIFEST.json"}:
            raise ValueError("unexpected recovery members")
        for name, record in records.items():
            safe_member(name)
            p = PurePosixPath(name)
            allowed = (len(p.parts) == 3 and p.parts[0] == "checkpoints"
                       and p.parts[1] in ("model1", "model2", "model3")
                       and p.name in {"history.csv", "last.pt", "best.pt", "last.pt.sha256",
                                      "best.pt.sha256", "last.pt.previous", "best.pt.previous",
                                      "last.pt.previous.sha256", "best.pt.previous.sha256"})
            allowed |= (len(p.parts) == 2 and p.parts[0] == "reports"
                        and p.name.startswith("CLOUD_") and p.suffix == ".json")
            allowed |= name in ("cloud_training_state.json", "configs/base.yaml", "configs/training_budget.json")
            if not allowed:
                raise ValueError("recovery member outside research checkpoint allowlist")
            h = hashlib.sha256(); size = 0
            with z.open(name) as f:
                for block in iter(lambda: f.read(4 * 1024**2), b""):
                    h.update(block); size += len(block)
            if size != record["bytes"] or h.hexdigest() != record["sha256"]:
                raise ValueError("recovery member checksum/size mismatch")
        completed = {}
        for model in ("model1", "model2", "model3"):
            completed[model] = _history(z.read(f"checkpoints/{model}/history.csv"))
            for leaf in ("last.pt", "best.pt"):
                name = f"checkpoints/{model}/{leaf}"
                if z.read(name + ".sha256").decode("ascii").strip() != records[name]["sha256"]:
                    raise ValueError("checkpoint sidecar mismatch")
        if completed["model1"] != 50 or completed["model2"] != 50 or completed["model3"] < 11:
            raise ValueError("expected completed M1/M2 and approved M3 epoch11 or later")
    return {"sha256": expected_sha, "bytes": source.stat().st_size,
            "verified_members": len(records), "files": records, "completed_epochs": completed,
            "next_m3_epoch": completed["model3"] + 1, "test_used": False}


def _checkpoint_tree(root):
    return {p.relative_to(root).as_posix(): file_sha(p)
            for p in sorted((root / "checkpoints").rglob("*")) if p.is_file()}


def restore_verified(source, root, expected_sha):
    root = Path(root)
    if (root / "checkpoints").exists():
        raise FileExistsError("never overwrite a live checkpoint directory")
    summary = inspect_recovery(source, expected_sha)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".m3-restore-", dir=root.parent) as directory:
        stage = Path(directory)
        with zipfile.ZipFile(source) as z:
            for name in summary["files"]:
                if not name.startswith(("checkpoints/", "reports/")):
                    continue
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as a, target.open("wb") as b:
                    shutil.copyfileobj(a, b, length=4 * 1024**2)
            for name in summary["files"]:
                if name.startswith("reports/"):
                    target = root / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() and file_sha(target) != summary["files"][name]["sha256"]:
                        os.replace(target, target.with_name(target.name + ".before_restore_" + uuid4().hex))
                    os.replace(stage / name, target)
            os.replace(stage / "checkpoints", root / "checkpoints")
    _atomic_json(root / ".m3_origin.json", {"source_sha256": expected_sha,
                 "checkpoints": _checkpoint_tree(root), "completed_epochs": summary["completed_epochs"]})
    return summary


def protect_completed(root):
    root = Path(root)
    def tree():
        return {n: h for n, h in _checkpoint_tree(root).items()
                if n.startswith(("checkpoints/model1/", "checkpoints/model2/"))}
    baseline = tree()
    if not baseline or any(_history((root / f"checkpoints/{m}/history.csv").read_bytes()) != 50
                           for m in ("model1", "model2")):
        raise ValueError("M1/M2 completion not verified")
    def check():
        if tree() != baseline:
            raise ValueError("completed M1/M2 artifacts changed")
    return check


def restore_remote_if_origin(root, handle, *, store=None):
    """Prefer newer durable state on a cold runtime; never replace working progress."""
    from src.utils.durable_backup import KaggleBackupStore, REMOTE_ARCHIVE_NAME
    root = Path(root)
    origin = json.loads((root / ".m3_origin.json").read_text())
    if _checkpoint_tree(root) != origin["checkpoints"]:
        return {"status": "LIVE_CHECKPOINT_PRESERVED", "test_used": False}
    store = store or KaggleBackupStore()
    try:
        version = store.metadata(handle)
    except Exception as error:
        code = getattr(getattr(error, "response", None), "status_code", None) or getattr(error, "error_code", None)
        if code == 404:
            return {"status": "APPROVED_ORIGIN_NO_REMOTE_YET", "test_used": False}
        raise
    with tempfile.TemporaryDirectory(prefix=".m3-remote-", dir=root.parent) as folder:
        folder = Path(folder)
        remote = store.download(handle, version, folder / "download")
        archive = Path(remote) / REMOTE_ARCHIVE_NAME
        if not archive.exists():
            probe = Path(remote) / "PRIVATE_BACKUP_PROBE.txt"
            expected_probe = "DOANTN research backup destination; no dataset, model or credentials."
            actual_files = {p.relative_to(remote).as_posix() for p in Path(remote).rglob("*") if p.is_file()}
            # KaggleHub's HTTP resolver writes this local bookkeeping file after
            # extraction. It is not a remote payload member. Permit only the
            # exact handle/version marker and only when it is empty.
            marker_name = f".complete/datasets/{handle}/{version}/bundle.complete"
            marker = Path(remote) / marker_name
            if marker.is_file() and marker.stat().st_size == 0:
                actual_files.discard(marker_name)
            if actual_files == {probe.name} and probe.read_text() == expected_probe:
                return {"status": "PRIVATE_PROBE_NO_CHECKPOINTS", "version": version, "test_used": False}
            raise ValueError("remote version has no verified recovery; no silent fallback")
        expected = archive.with_name(archive.name + ".sha256").read_text().strip()
        summary = inspect_recovery(archive, expected)
        for name, digest in origin["checkpoints"].items():
            if name.startswith(("checkpoints/model1/", "checkpoints/model2/")):
                if summary["files"].get(name, {}).get("sha256") != digest:
                    raise ValueError("remote backup would change completed M1/M2")
        if summary["completed_epochs"]["model3"] < origin["completed_epochs"]["model3"]:
            raise ValueError("remote M3 backup is older than approved origin")
        restored = folder / "restored"
        restore_verified(archive, restored, expected)
        preserved = root.parent / ("m3_preserved_origin_" + uuid4().hex)
        os.replace(root / "checkpoints", preserved)
        try:
            os.replace(restored / "checkpoints", root / "checkpoints")
        except OSError:
            os.replace(preserved, root / "checkpoints"); raise
        # Keep the original fingerprint: a subsequent setup rerun must preserve this working state.
        result = {"status": "REMOTE_RESTORED", "version": version, "sha256": expected,
                  "preserved_origin": str(preserved), "completed_epochs": summary["completed_epochs"], "test_used": False}
        _atomic_json(root / "reports/CLOUD_M3_REMOTE_RESTORE.json", result)
        return result


class EpochBackupGate:
    def __init__(self, root, handle, publisher, *, deadline=None, clock=time.time):
        self.root, self.handle, self.publisher = Path(root), handle, publisher
        self.deadline, self.clock = deadline, clock
        self.protect = protect_completed(self.root)
        self.verified_epoch = None
        self.failed = False

    def commit(self, epoch):
        try:
            self.protect()
            actual = _history((self.root / "checkpoints/model3/history.csv").read_bytes())
            if actual != epoch or not 11 <= epoch <= 50:
                raise ValueError("backup milestone does not match completed M3 history")
            checkpoint = self.root / "checkpoints/model3/last.pt"
            expected = file_sha(checkpoint)
            if checkpoint.with_name(checkpoint.name + ".sha256").read_text().strip() != expected:
                raise ValueError("latest checkpoint sidecar mismatch")
            receipt = self.publisher(epoch)
            if (receipt.get("status") != "REMOTE_VERIFIED" or receipt.get("handle") != self.handle
                    or receipt.get("is_private") is not True or receipt.get("fresh_restore_pass") is not True
                    or type(receipt.get("version")) is not int or receipt["version"] < 1
                    or receipt.get("test_used") is not False
                    or receipt.get("completed_epochs") != {"model1": 50, "model2": 50, "model3": epoch}
                    or receipt.get("checkpoint_sha256s", {}).get("checkpoints/model3/last.pt") != expected):
                raise RuntimeError("exact Private epoch recovery not verified; training must stop")
            self.protect()
            if file_sha(checkpoint) != expected:
                raise ValueError("checkpoint changed during synchronous backup")
            _atomic_json(self.root / f"reports/CLOUD_M3_EPOCH_BACKUP_{epoch:04d}.json", receipt)
            self.verified_epoch = epoch
            return receipt
        except BaseException:
            self.failed = True
            raise

    def before_epoch(self, epoch):
        if self.failed or self.verified_epoch != epoch or not 11 <= epoch < 50:
            raise RuntimeError("next M3 epoch blocked until previous epoch is durably verified")
        if self.deadline is not None and self.clock() >= self.deadline:
            raise RuntimeError("safe session deadline reached; last epoch already backed up")
        self.protect()


def install_epoch_gate(trainer, gate):
    """Hook only the existing epoch summary after history/latest/best commits."""
    epoch_function = trainer.train_epoch
    output = getattr(trainer, "print", builtins.print)
    def epoch(*args, **kwargs):
        gate.before_epoch(kwargs["epoch"])
        return epoch_function(*args, **kwargs)
    def emit(*args, **kwargs):
        output(*args, **kwargs)
        if len(args) != 1 or not isinstance(args[0], str):
            return
        try:
            item = json.loads(args[0])
        except ValueError:
            return
        if not isinstance(item, dict) or not {"model", "epoch", "train_loss", "val_wer"} <= item.keys():
            return
        if item["model"] != "model3":
            raise RuntimeError("M3-only runner received an unexpected model epoch")
        receipt = gate.commit(item["epoch"])
        output("M3_EPOCH_PRIVATE_VERIFIED", json.dumps({"epoch": item["epoch"],
                "version": receipt["version"], "sha256": receipt["sha256"], "test_used": False}), flush=True)
    trainer.train_epoch, trainer.print = epoch, emit
