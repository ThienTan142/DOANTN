import pytest

from scripts.download_dataset import pinned_inventory, require_rights


def test_parquet_download_requires_reviewed_rights(tmp_path):
    with pytest.raises(PermissionError):
        require_rights(tmp_path / "absent.json")
    record = tmp_path / "rights.json"
    record.write_text('{"confirmed": true}', encoding="utf-8")
    with pytest.raises(PermissionError):
        require_rights(record)


def test_download_uses_pinned_local_inventory():
    shards = pinned_inventory()
    assert len(shards) == 169
    assert all(item["path"].endswith(".parquet") and len(item["sha256"]) == 64
               for item in shards)
