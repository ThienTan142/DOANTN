import copy

import pytest
import torch

from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.epoch_engine import train_epoch


class TinyDataset:
    def __init__(self):
        self.records = [{"frames": 4, "key": str(i)} for i in range(12)]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return {"features": torch.full((4, 137, 7), (i+1)/12),
                "ids": [1+(i % 2)], "glosses": ["a" if i % 2 == 0 else "b"], "key": str(i)}


class TinyModel(torch.nn.Module):
    def __init__(self, dropout=0.2, fail_large=False):
        super().__init__()
        self.dropout = torch.nn.Dropout(dropout)
        self.head = torch.nn.Linear(7, 3)
        self.fail_large = fail_large

    def forward(self, x, lengths):
        if self.fail_large and len(x) > 1:
            raise torch.cuda.OutOfMemoryError("synthetic OOM for resource recovery regression")
        return self.head(self.dropout(x.mean(dim=2))), lengths


SETTINGS = {"batch_size": 2, "gradient_accumulation": 2, "length_bucket_window": 8, "gradient_clip": 1.0}


def setup_model(dropout=0.2, fail_large=False):
    torch.set_num_threads(2)
    torch.manual_seed(17)
    model = TinyModel(dropout, fail_large)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return model, optimizer, scheduler, scaler


def epoch(model, optimizer, scaler, **kwargs):
    return train_epoch(model, optimizer, scaler, TinyDataset(), epoch=0, seed=42, settings=SETTINGS,
                       device=torch.device("cpu"), id_to_gloss={1: "a", 2: "b"}, use_amp=False,
                       checkpoint_interval=1, **kwargs)


def test_mid_epoch_resume_preserves_rng_sampler_optimizer_and_updates(tmp_path):
    baseline, opt, _, scaler = setup_model()
    expected = epoch(baseline, opt, scaler)
    model, opt, scheduler, scaler = setup_model()
    path = tmp_path / "last.pt"

    class Interrupted(Exception):
        pass

    def checkpoint(progress):
        save_checkpoint(path, model, opt, scheduler, epoch=0, best_wer=1.0,
                        identity={"test": True}, config={}, scaler=scaler, training_progress=progress)
        if progress["global_update"] == 1:
            raise Interrupted()

    with pytest.raises(Interrupted):
        epoch(model, opt, scaler, save_boundary=checkpoint)
    resumed, opt2, scheduler2, scaler2 = setup_model()
    state = load_checkpoint(path, resumed, opt2, scheduler2, {"test": True}, scaler=scaler2)
    actual = epoch(resumed, opt2, scaler2, progress=state["training_progress"])
    assert actual["global_update"] == expected["global_update"] == 3
    assert actual["seen"] == expected["seen"] == 12
    assert actual["counts"] == expected["counts"]
    assert actual["loss_sum"] == expected["loss_sum"]
    for a, b in zip(baseline.parameters(), resumed.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    # Re-entering a fully completed epoch must perform no further update.
    before = copy.deepcopy(resumed.state_dict())
    again = epoch(resumed, opt2, scaler2, progress=actual)
    assert again["global_update"] == 3
    for key in before:
        assert torch.equal(before[key], resumed.state_dict()[key])


def test_oom_halves_microbatch_without_changing_group_or_sample_schedule():
    baseline, opt, _, scaler = setup_model(dropout=0)
    expected = epoch(baseline, opt, scaler)
    adapted, opt2, _, scaler2 = setup_model(dropout=0, fail_large=True)
    actual = epoch(adapted, opt2, scaler2)
    assert actual["micro_batch"] == 1 and actual["oom_reductions"] == 1
    assert actual["seen"] == expected["seen"] == 12
    assert actual["global_update"] == expected["global_update"] == 3
    assert actual["schedule_sha256"] == expected["schedule_sha256"]
    for a, b in zip(baseline.parameters(), adapted.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-7)


def test_low_ram_inside_accumulation_saves_pre_window_state_and_resumes(tmp_path, monkeypatch):
    from src.training import epoch_engine
    baseline, opt, _, scaler = setup_model()
    expected = epoch(baseline, opt, scaler)
    model, opt, scheduler, scaler = setup_model()
    path = tmp_path / "paused.pt"
    calls = 0
    original = epoch_engine._guard

    def low_ram(minimum=512):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise MemoryError("simulated RAM floor after first accumulated microbatch")
        original(minimum)

    def checkpoint(progress):
        save_checkpoint(path, model, opt, scheduler, epoch=0, best_wer=1.0,
                        identity={"test": True}, config={}, scaler=scaler, training_progress=progress)

    monkeypatch.setattr(epoch_engine, "_guard", low_ram)
    with pytest.raises(MemoryError, match="boundary"):
        epoch(model, opt, scaler, save_boundary=checkpoint)
    monkeypatch.setattr(epoch_engine, "_guard", original)
    resumed, opt2, scheduler2, scaler2 = setup_model()
    state = load_checkpoint(path, resumed, opt2, scheduler2, {"test": True}, scaler=scaler2)
    assert state["training_progress"]["next_batch"] == 0
    assert state["training_progress"]["seen"] == 0
    actual = epoch(resumed, opt2, scaler2, progress=state["training_progress"])
    assert actual["global_update"] == expected["global_update"] == 3
    for a, b in zip(baseline.parameters(), resumed.parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
