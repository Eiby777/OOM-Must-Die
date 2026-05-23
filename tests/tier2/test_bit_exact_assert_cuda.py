"""AD-8 tier2 gate: CUDA BitExactAsserter path."""

from __future__ import annotations

import pytest
import torch

from divineimage.engine.runner import Engine
from divineimage.exceptions import BitExactFailure
from divineimage.harness.bit_exact_assert import BitExactAsserter

pytestmark = pytest.mark.gpu


def test_identical_cuda_tensors_pass() -> None:
    device = torch.device("cuda")
    expected = torch.tensor([1.0, 2.0], dtype=torch.float16, device=device)
    actual = expected.clone()
    BitExactAsserter().assert_identical_cuda(expected, actual)


def test_cuda_mismatch_raises_bit_exact_failure() -> None:
    device = torch.device("cuda")
    expected = torch.tensor([1.0], dtype=torch.float16, device=device)
    actual = torch.tensor([2.0], dtype=torch.float16, device=device)
    with pytest.raises(BitExactFailure, match="CUDA tensors differ"):
        BitExactAsserter().assert_identical_cuda(expected, actual)


def test_engine_step_log_contract() -> None:
    engine = Engine()
    assert engine.step_log.determinism_flags["deterministic_algorithms"] is True
    assert engine.step_log.first_mismatch() is None
    engine.step_log.record_mismatch(step=3, tensor="latent", delta=1.0)
    mismatch = engine.step_log.first_mismatch()
    assert mismatch == {"step": 3, "tensor": "latent", "delta": 1.0}
    assert isinstance(engine.step_log.paging_state, dict)


def test_probe_callback_matches_runner_call_site() -> None:
    engine = Engine(probe=_RecordingProbe())
    engine.notify_step(1, "unet.down.0", transfer_ms=0.5, compute_ms=1.0)
    assert _RecordingProbe.last_call == {
        "step": 1,
        "block_id": "unet.down.0",
        "transfer_ms": 0.5,
        "compute_ms": 1.0,
    }


class _RecordingProbe:
    last_call: dict[str, object] | None = None

    def on_step(
        self,
        *,
        step: int,
        block_id: str,
        transfer_ms: float | None = None,
        compute_ms: float | None = None,
    ) -> None:
        _RecordingProbe.last_call = {
            "step": step,
            "block_id": block_id,
            "transfer_ms": transfer_ms,
            "compute_ms": compute_ms,
        }
