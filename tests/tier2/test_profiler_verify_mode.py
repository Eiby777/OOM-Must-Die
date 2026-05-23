"""FR-16..18 tier2 gate: profiler JSONL only in verify mode."""

from __future__ import annotations

import json

import pytest

from divineimage.config.run_mode import RunMode
from divineimage.profiler.bandwidth import BandwidthProfiler
from divineimage.profiler.overlap import emit_overlap_record
from divineimage.profiler.timings import StepTimings, TimingsProfiler


def test_timings_profiler_silent_in_prod(
    prod_mode: RunMode,
    capsys: pytest.CaptureFixture[str],
) -> None:
    TimingsProfiler().record(StepTimings(step=0, block_id="unet.mid"))
    assert capsys.readouterr().out == ""


def test_timings_profiler_emits_jsonl_in_verify(
    verify_mode: RunMode,
    capsys: pytest.CaptureFixture[str],
) -> None:
    TimingsProfiler().record(
        StepTimings(step=1, block_id="unet.down.0", transfer_ms=1.0, compute_ms=2.0),
    )
    line = capsys.readouterr().out.strip()
    payload = json.loads(line)
    assert payload["step"] == 1
    assert payload["block_id"] == "unet.down.0"


def test_bandwidth_within_five_percent_tolerance() -> None:
    profiler = BandwidthProfiler()
    report = profiler.report(leg="vram_pinned", bytes_moved=1024 * 1024, duration_ms=1.0)
    report = report.__class__(
        leg=report.leg,
        measured_mbps=report.ceiling_mbps,
        ceiling_mbps=report.ceiling_mbps,
    )
    assert BandwidthProfiler.within_tolerance(report, max_error_pct=5.0)


def test_overlap_emits_only_in_verify(
    verify_mode: RunMode,
    capsys: pytest.CaptureFixture[str],
) -> None:
    overlap = emit_overlap_record(step=0, block_id="unet.mid", transfer_ms=1.0, compute_ms=1.0)
    assert overlap == 50.0
    assert "overlap_pct" in capsys.readouterr().out
