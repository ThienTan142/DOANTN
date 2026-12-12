import torch
import pytest

from src.training.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_restores_weights_optimizer_and_epoch(tmp_path):
    model = torch.nn.Linear(2, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    path = tmp_path / "last.pt"
    identity = {"variant": "model1", "vocabulary_sha256": "abc"}
    before = model.weight.detach().clone()
    save_checkpoint(path, model, optimizer, scheduler, epoch=1, best_wer=0.5,
                    identity=identity, config={"seed": 42}, bad_epochs=2)
    with torch.no_grad():
        model.weight.fill_(9)
    loaded = load_checkpoint(path, model, optimizer, scheduler, identity)
    assert loaded["epoch"] == 1 and loaded["bad_epochs"] == 2
    assert torch.equal(model.weight, before)


def test_checkpoint_restores_optimizer_scheduler_and_rng(tmp_path):
    model = torch.nn.Linear(2, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    scheduler.step()
    path = tmp_path / "last.pt"
    identity = {"variant": "model1"}
    original = model.weight.detach().clone()
    original_step = optimizer.state[model.weight]["step"].clone()
    save_checkpoint(path, model, optimizer, scheduler, epoch=1, best_wer=0.4,
                    identity=identity, config={}, scaler=scaler)
    expected_random = torch.rand(1)
    with torch.no_grad():
        model.weight.fill_(0)
    optimizer.state.clear()
    scheduler.step()
    payload = load_checkpoint(path, model, optimizer, scheduler, identity, scaler=scaler)
    assert payload["epoch"] == 1
    assert torch.equal(model.weight, original)
    assert torch.equal(optimizer.state[model.weight]["step"], original_step)
    assert scheduler.last_epoch == 1
    assert torch.equal(torch.rand(1), expected_random)


@pytest.mark.parametrize("damage", ["data", "missing_current", "hash_bytes"])
def test_recovered_previous_checkpoint_can_save_and_resume_again(tmp_path, damage):
    from src.training.checkpoint_files import checkpoint_present
    model = torch.nn.Linear(2, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    path = tmp_path / "last.pt"
    for epoch in (1, 2):
        save_checkpoint(path, model, optimizer, scheduler, epoch=epoch, best_wer=0.4,
                        identity={"test": True}, config={})
    if damage == "data":
        path.write_bytes(b"interrupted checkpoint write")
    elif damage == "missing_current":
        path.unlink()
        path.with_suffix(".pt.sha256").unlink()
    else:
        path.with_suffix(".pt.sha256").write_bytes(b"\xff")
    assert checkpoint_present(path), "Never initialize a fresh model when a previous pair exists"
    recovered = load_checkpoint(path, model, optimizer, scheduler, {"test": True})
    assert recovered["epoch"] == 1
    save_checkpoint(path, model, optimizer, scheduler, epoch=2, best_wer=0.4,
                    identity={"test": True}, config={})
    assert load_checkpoint(path, model, optimizer, scheduler, {"test": True})["epoch"] == 2


@pytest.mark.parametrize("failure_move", [1, 2, 3, 4])
def test_checkpoint_commit_interruption_always_leaves_a_recoverable_pair(tmp_path, monkeypatch, failure_move):
    from src.training import checkpoint
    model = torch.nn.Linear(2, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    path = tmp_path / "last.pt"
    for epoch in (1, 2):
        save_checkpoint(path, model, optimizer, scheduler, epoch=epoch, best_wer=0.4,
                        identity={"test": True}, config={})
    original = checkpoint.os.replace
    moves = 0

    def interrupted(source, target):
        nonlocal moves
        moves += 1
        if moves == failure_move:
            raise OSError("simulated interruption at file commit")
        return original(source, target)

    monkeypatch.setattr(checkpoint.os, "replace", interrupted)
    with pytest.raises(OSError, match="simulated interruption"):
        save_checkpoint(path, model, optimizer, scheduler, epoch=3, best_wer=0.4,
                        identity={"test": True}, config={})
    monkeypatch.setattr(checkpoint.os, "replace", original)
    recovered = load_checkpoint(path, model, optimizer, scheduler, {"test": True})
    assert recovered["epoch"] == 2
