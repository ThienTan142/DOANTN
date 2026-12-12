import json

import pytest

from src.training.budget import load_epoch_limit


def write_budget(root, limit=50, horizon=150, schema=1):
    path = root / "configs/training_budget.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"schema": schema, "max_total_epochs_per_model": limit,
                                "scheduler_horizon_epochs": horizon}), encoding="utf-8")


def test_total_epoch_limit_is_separate_from_original_scheduler_horizon(tmp_path):
    write_budget(tmp_path)
    assert load_epoch_limit(tmp_path, 150) == 50


def test_missing_budget_fails_closed_instead_of_silently_reverting_to_150(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_epoch_limit(tmp_path, 150)


@pytest.mark.parametrize("limit", [0, -1, 151, 50.5, True])
def test_invalid_or_extended_budgets_are_rejected(tmp_path, limit):
    write_budget(tmp_path, limit=limit)
    with pytest.raises(ValueError):
        load_epoch_limit(tmp_path, 150)


@pytest.mark.parametrize("horizon,schema", [(50, 1), (150, 2)])
def test_budget_cannot_change_scheduler_or_use_unknown_schema(tmp_path, horizon, schema):
    write_budget(tmp_path, horizon=horizon, schema=schema)
    with pytest.raises(ValueError):
        load_epoch_limit(tmp_path, 150)


def test_controller_cache_identity_includes_the_execution_budget(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts import autonomous_runner
    from src.utils.task_state import fingerprint

    monkeypatch.setattr(autonomous_runner, "ROOT", tmp_path)
    args = SimpleNamespace(storage_root=tmp_path)
    write_budget(tmp_path, limit=50)
    previous = fingerprint(autonomous_runner._paths(args, "train1"))
    write_budget(tmp_path, limit=30)
    assert fingerprint(autonomous_runner._paths(args, "train1")) != previous
