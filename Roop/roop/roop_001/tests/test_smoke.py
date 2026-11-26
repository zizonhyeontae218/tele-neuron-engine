"""CPU integration checks for causal, trainable Roop sessions."""

from dataclasses import replace
import json
import sys
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from roop.roop_001.checkpoint import load_checkpoint
from roop.roop_001.config import load_config
from roop.roop_001.model import RoopModel
from roop.roop_001.train import main as train_main


@pytest.fixture
def model():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2718)
            yield RoopModel(load_config("tiny"))
    finally:
        torch.set_num_threads(previous_threads)


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)


def test_extended_schedule_resumes_exactly(tmp_path, monkeypatch, capsys):
    def train(*args):
        monkeypatch.setattr(sys, "argv", ["train", *map(str, args)])
        train_main()

    original = tmp_path / "original.pt"
    direct = tmp_path / "direct.pt"
    interrupted = tmp_path / "interrupted.pt"
    previous_threads = torch.get_num_threads()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        with torch.random.fork_rng(devices=[]):
            train("--config", "tiny", "--device", "cpu", "--steps", 3, "--warmup-steps", 1,
                  "--batch-size", 1, "--seq-len", 8, "--val-batches", 1, "--output", original)
            assert load_checkpoint(original)["optimizer"]["param_groups"][0]["lr"] == 0.0
            capsys.readouterr()

            extension = ("--resume", original, "--extend-to", 7, "--config", "tiny")
            train(*extension, "--output", direct)
            rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
            first_update = next(row for row in rows if "train_loss" in row)
            assert first_update["step"] == 4
            assert first_update["lr"] == 0.003

            train(*extension, "--stop-after", 5, "--output", interrupted)
            train("--resume", interrupted)
    finally:
        torch.set_num_threads(previous_threads)
        torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)

    expected = load_checkpoint(direct)
    resumed = load_checkpoint(interrupted)
    assert resumed["training"]["schedule_start"] == 3
    assert resumed["training"]["step"] == 7
    assert resumed["scheduler"]["last_epoch"] == 4
    assert all(state["step"].item() == 7 for state in resumed["optimizer"]["state"].values())
    assert resumed["scheduler"] == expected["scheduler"]
    torch.testing.assert_close(resumed["model"], expected["model"], rtol=0, atol=0)
    torch.testing.assert_close(resumed["optimizer"]["state"], expected["optimizer"]["state"], rtol=0, atol=0)


@torch.inference_mode()
def test_causal_logits_and_input_conditioned_modulation(model):
    model.eval()
    ids = torch.arange(1, 13).unsqueeze(0)
    original = model(ids, loops=3, return_diagnostics=True)
    assert len(original.modulations) == 3
    first, second, third = original.modulations
    assert first.count_nonzero() == 0
    assert not torch.allclose(second, first)
    assert not torch.allclose(second, third)
    assert max(gates.abs().max() for gates in original.modulations) <= 1

    # Compare prefixes ending inside the first chunk and at a memory boundary.
    for prefix in (2, model.config.memory_chunk_size):
        changed = ids.clone()
        changed[:, prefix:] += 70
        alternative = model(changed, loops=3, return_diagnostics=True)
        assert_close(original.logits[:, :prefix], alternative.logits[:, :prefix])
        for reference, actual in zip(original.modulations, alternative.modulations, strict=True):
            assert_close(actual[:, :prefix], reference[:, :prefix])
        assert not torch.allclose(second[:, prefix:], alternative.modulations[1][:, prefix:])

    no_modulation = model(ids, loops=3, modulation=False, return_diagnostics=True)
    no_memory = model(ids, loops=3, memory=False, return_diagnostics=True)
    assert no_modulation.modulations is None
    assert not torch.allclose(no_modulation.logits, original.logits)
    assert no_memory.state.memory is None
    assert no_memory.state.pending is None
    assert not torch.allclose(no_memory.logits, original.logits)
    assert not torch.allclose(no_memory.modulations[1], second)


@torch.inference_mode()
def test_streaming_matches_full_sequence_and_bounds_virtual_depth_cache(model):
    model.eval()
    config = model.config
    ids = torch.arange(1, 16).unsqueeze(0)
    full = model(ids, loops=3)
    for lengths in ([1] * ids.shape[1], [3, 2, 6, 4]):
        state = None
        logits = []
        position = 0
        for length in lengths:
            # Inspect the positions and cache actually received by every invocation
            # of the first physical recurrent block.
            with patch.object(model.recurrent[0], "forward", wraps=model.recurrent[0].forward) as run:
                output = model(ids[:, position:position + length], state, loops=3)
            for start in range(0, len(run.call_args_list), 3):
                segment = run.call_args_list[start:start + 3]
                segment_length = segment[0].args[1].numel()
                expected_positions = torch.arange(position, position + segment_length)
                for loop, call in enumerate(segment):
                    assert_close(call.args[1], expected_positions)
                    if start == 0 and state is not None:
                        depth = config.prelude_layers + loop * config.recurrent_layers
                        assert call.args[2] is state.kv[depth]
                position += segment_length

            state = output.state
            logits.append(output.logits)
            assert state.position == position
            assert len(state.kv) == config.depth(3)
            assert len({key.data_ptr() for key, _ in state.kv}) == config.depth(3)
            for key, value in state.kv:
                assert key.shape == value.shape == (
                    1, config.n_kv_heads, min(position, config.attention_window), config.head_dim,
                )

        assert_close(torch.cat(logits, dim=1), full.logits)
        assert_close(state.kv, full.state.kv)
        assert_close(state.memory.weights, full.state.memory.weights)
        assert_close(state.memory.momentum, full.state.memory.momentum)
        assert_close(state.pending, full.state.pending)


@torch.inference_mode()
def test_memory_writes_once_per_chunk_and_isolates_sessions(model):
    model.eval()
    chunk = model.config.memory_chunk_size
    tokens = torch.arange(1, 3 * chunk + 1).unsqueeze(0)
    other_tokens = tokens + 50
    parameters = {name: value.detach().clone() for name, value in model.named_parameters()}
    start = model.initial_state(1)
    other_start = model.initial_state(1)
    start_weights = tuple(weight.clone() for weight in start.memory.weights)

    with patch.object(model.titans, "update", wraps=model.titans.update) as update:
        partial = model(tokens[:, :chunk - 1], start)
        assert update.call_count == 0
        assert partial.state.memory is start.memory
        assert partial.state.pending.shape[1] == chunk - 1
        other_chunk = model(other_tokens[:, :chunk], other_start)
        assert update.call_count == 1
        completed = model(tokens[:, chunk - 1:chunk], partial.state)
        assert update.call_count == 2
        assert completed.state.pending is None
        assert any(
            not torch.equal(actual, initial)
            for actual, initial in zip(completed.state.memory.weights, start_weights, strict=True)
        )
        assert all(delta.count_nonzero() for delta in completed.state.memory.momentum)
        assert_close(start.memory.weights, start_weights)
        assert_close(other_start.memory.weights, start_weights)
        assert all(delta.count_nonzero() == 0 for delta in start.memory.momentum)

        second = model(tokens[:, chunk:], completed.state)
        assert update.call_count == 4
        other_second = model(other_tokens[:, chunk:], other_chunk.state)
        assert update.call_count == 6
        assert all(call.args[0].shape[1] == chunk for call in update.call_args_list)

    batched = model(torch.cat((tokens, other_tokens)))
    streams = ((partial, completed, second), (other_chunk, other_second))
    for row, (ids, stream) in enumerate(zip((tokens, other_tokens), streams, strict=True)):
        standalone = model(ids)
        assert_close(torch.cat(tuple(output.logits for output in stream), dim=1), standalone.logits)
        assert_close(batched.logits[row:row + 1], standalone.logits)
        for observed, expected in zip(batched.state.memory.weights, standalone.state.memory.weights, strict=True):
            assert_close(observed[row:row + 1], expected)
        for observed, expected in zip(batched.state.memory.momentum, standalone.state.memory.momentum, strict=True):
            assert_close(observed[row:row + 1], expected)

    next_token = torch.tensor([[101]])
    recalled = model(next_token, second.state, return_diagnostics=True)
    initial_memory = replace(second.state, memory=start.memory)
    fresh = model(next_token, initial_memory, return_diagnostics=True)
    assert not torch.allclose(recalled.logits, fresh.logits)
    assert not torch.allclose(recalled.modulations[1], fresh.modulations[1])

    for name, value in model.named_parameters():
        torch.testing.assert_close(value, parameters[name], rtol=0, atol=0)


@pytest.mark.parametrize("mixed_precision", [False, True], ids=["fp32", "bf16-checkpoint"])
def test_short_learning_reaches_all_active_paths(model, mixed_precision):
    model.set_gradient_checkpointing(mixed_precision)
    batch = torch.tensor([[11, 12, 13, 14] * 3 + [11], [31, 32, 33, 34] * 3 + [31]])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
    losses = []
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=mixed_precision):
            output = model(batch[:, :-1], loops=3)
            loss = F.cross_entropy(output.logits.transpose(1, 2), batch[:, 1:])
        assert output.logits.dtype == (torch.bfloat16 if mixed_precision else torch.float32)
        assert all(weight.dtype == torch.float32 for weight in output.state.memory.weights)
        assert torch.isfinite(output.logits).all()
        assert torch.isfinite(loss)
        loss.backward()
        if not losses:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            active_weights = (
                model.recurrent[0].q.base.weight,
                model.recurrent[0].q.a.weight,
                model.recurrent[0].q.b.weight,
                model.controller.context.weight,
                model.controller.delta.weight,
                model.controller.retain.weight,
                model.memory_gate,
                model.titans.query.weight,
                model.titans.key.weight,
                model.titans.value.weight,
                model.titans.memory_in.weight,
                model.titans.memory_out.weight,
            )
            assert all(weight.grad.count_nonzero() for weight in active_weights)
            assert (model.titans.update_rates.weight.grad.count_nonzero(dim=1) > 0).all()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.8, losses
