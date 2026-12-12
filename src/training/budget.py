"""Total-epoch execution cap, independent of checkpointed optimizer policy."""
import json
from pathlib import Path


def load_epoch_limit(root: Path, scheduler_horizon: int) -> int:
    """Fail closed if a portable package omits the approved execution budget.

    The original base configuration and scheduler horizon stay unchanged so
    an existing run can resume with the same learning-rate trajectory.
    """
    policy = json.loads((root / "configs/training_budget.json").read_text(encoding="utf-8"))
    if type(policy.get("schema")) is not int or policy["schema"] != 1:
        raise ValueError("unknown training budget schema")
    horizon = policy.get("scheduler_horizon_epochs")
    if type(horizon) is not int or horizon != scheduler_horizon:
        raise ValueError("execution budget must preserve the original scheduler horizon")
    limit = policy.get("max_total_epochs_per_model")
    if type(limit) is not int or not 1 <= limit <= scheduler_horizon:
        raise ValueError("total epoch limit must be positive and cannot extend the original budget")
    return limit
