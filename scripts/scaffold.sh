#!/usr/bin/env bash
# M0+: generate empty DivineImage stub tree (idempotent).
# Authoritative layout: architecture.md Step 6 — Complete Project Directory Structure
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

write_if_missing() {
  local path="$1"
  local content="$2"
  if [[ -f "$path" ]]; then
    return 0
  fi
  mkdir -p "$(dirname "$path")"
  printf '%s\n' "$content" >"$path"
}

write_if_missing "src/divineimage/py.typed" ""
write_if_missing "src/divineimage/__init__.py" '__version__ = "0.0.0"
'

write_if_missing "src/divineimage/exceptions.py" '"""Typed exceptions for DivineImage."""


class DivineImageError(Exception):
    """Base exception for DivineImage."""


class VBudgetExceeded(DivineImageError):
    """VRAM budget V_max would be exceeded."""


class BitExactFailure(DivineImageError):
    """Bit-Exact assertion failed."""


class DeterminismViolation(DivineImageError):
    """Determinism contract violated."""
'

write_if_missing "src/divineimage/cli.py" '"""CLI entry point — AD-11: generate, capture-reference, verify."""


def main() -> None:
    """Placeholder CLI stub for M0+ scaffold."""
'

# config/
write_if_missing "src/divineimage/config/__init__.py" '"""Runtime configuration package."""

from divineimage.config.run_mode import RunMode

__all__ = ["RunMode", "load_config"]


def load_config() -> None:
    """Load engine config from CLI > env > defaults (stub)."""
'

write_if_missing "src/divineimage/config/schema.py" '"""EngineConfig and MemoryConfig dataclasses (stub)."""

from __future__ import annotations

import os
from collections.abc import Mapping

from divineimage.config.run_mode import RunMode


def resolve_run_mode(
    *,
    cli_mode: str | None = None,
    env: Mapping[str, str] | None = None,
) -> RunMode:
    """Resolve run mode with AD-12 precedence: CLI > env > defaults (stub)."""
    _ = cli_mode
    _ = env or os.environ
    return RunMode.PROD
'

write_if_missing "src/divineimage/config/run_mode.py" '"""RunMode enum and current_mode singleton (AD-13)."""

from enum import Enum


class RunMode(Enum):
    """Execution mode: verify (instrumented) or prod (latency-gated)."""

    VERIFY = "verify"
    PROD = "prod"


current_mode: RunMode = RunMode.PROD
'

write_if_missing "src/divineimage/config/determinism.py" '"""Determinism flags and per-GPU manifest (AD-8)."""


def apply_global_flags() -> None:
    """Apply cuDNN/cuBLAS deterministic flags once before any CUDA op (stub)."""
'

write_if_missing "src/divineimage/config/defaults.py" '"""Default constants: V_MAX_MB, tier thresholds, pinned RAM cap."""

V_MAX_MB = 5120
PINNED_RAM_CAP_MB = 16384

TIER_VRAM = "vram"
TIER_PINNED = "pinned"
TIER_DISK = "disk"
'

# loader/
write_if_missing "src/divineimage/loader/__init__.py" '"""Checkpoint loader — init order: reorder → schedule_builder → schedule."""
'

write_if_missing "src/divineimage/loader/schedule.py" '"""Frozen Schedule dataclass — builder ↔ scheduler contract."""
'

write_if_missing "src/divineimage/loader/safetensors_reader.py" '"""mmap safetensors reader and DiskBackend protocol (AD-4)."""
'

write_if_missing "src/divineimage/loader/reorder.py" '"""AD-10: 4KB-aligned execution-order weight reorder (stub)."""
'

write_if_missing "src/divineimage/loader/schedule_builder.py" '"""Residency classification → frozen Schedule (stub)."""
'

# engine/
write_if_missing "src/divineimage/engine/__init__.py" '"""Streaming inference engine."""

from divineimage.engine.runner import Engine

__all__ = ["Engine"]
'

write_if_missing "src/divineimage/engine/block.py" '"""Block dataclass and Residency enum — pool ↔ pager contract."""
'

write_if_missing "src/divineimage/engine/block_pool.py" '"""VRAM block pool (stub)."""
'

write_if_missing "src/divineimage/engine/pinned_pool.py" '"""AD-6: pinned RAM pool with 16 GB cap (stub)."""
'

write_if_missing "src/divineimage/engine/memory_manager.py" '"""Orchestrates pools, pager, and memory policy (stub)."""
'

write_if_missing "src/divineimage/engine/memory_policy.py" '"""V_max enforcement: is this allocation allowed? (stub)."""
'

write_if_missing "src/divineimage/engine/eviction_policy.py" '"""Eviction policy — which blocks to evict (stub)."""
'

write_if_missing "src/divineimage/engine/probe.py" '"""ProbeCallback protocol — mid-pipeline observability slot (M0 stub)."""
'

write_if_missing "src/divineimage/engine/runner.py" '"""Engine facade — determinism init and step loop (stub)."""


class Engine:
    """Streaming inference engine facade."""
'

write_if_missing "src/divineimage/engine/tier_transport/__init__.py" '"""AD-2 tier transport leg selector (stub)."""
'

write_if_missing "src/divineimage/engine/tier_transport/vram_pinned.py" '"""VRAM ↔ pinned tier moves (stub)."""
'

write_if_missing "src/divineimage/engine/tier_transport/pinned_disk.py" '"""Pinned ↔ disk tier moves (stub)."""
'

write_if_missing "src/divineimage/engine/tier_transport/vram_disk.py" '"""VRAM ↔ disk tier moves (stub)."""
'

write_if_missing "src/divineimage/engine/streams/__init__.py" '"""CUDA stream orchestration sub-package."""
'

write_if_missing "src/divineimage/engine/streams/stream_pool.py" '"""cudaStream_t lifecycle (stub)."""
'

write_if_missing "src/divineimage/engine/streams/event.py" '"""CudaEvent wrapper — event_graph ↔ prefetch contract (stub)."""
'

write_if_missing "src/divineimage/engine/streams/event_graph.py" '"""cudaEvent dependency DAG (stub)."""
'

write_if_missing "src/divineimage/engine/streams/prefetch_coordinator.py" '"""Consumes Schedule, issues async H2D prefetch (stub)."""
'

write_if_missing "src/divineimage/engine/streams/eviction.py" '"""Stream-side eviction execution only (stub)."""
'

write_if_missing "src/divineimage/engine/streams/activation_pager.py" '"""FR-9 activation paging — requests eviction from tier_transport (stub)."""
'

write_if_missing "src/divineimage/engine/streams/stream_orchestrator.py" '"""Stream lifecycle and assignment — AD-5 (stub)."""
'

# pipelines/
write_if_missing "src/divineimage/pipelines/__init__.py" '"""Diffusion pipelines."""

__all__: list[str] = []
'

write_if_missing "src/divineimage/pipelines/protocol.py" '"""PipelineProtocol — anchor before pipeline implementations (stub)."""
'

write_if_missing "src/divineimage/pipelines/text_to_image.py" '"""Text-to-image pipeline (stub)."""
'

write_if_missing "src/divineimage/pipelines/image_to_image.py" '"""Image-to-image pipeline (stub)."""
'

write_if_missing "src/divineimage/pipelines/video.py" '"""Text-to-video pipeline — stretch M3+ (stub)."""
'

# vae/
write_if_missing "src/divineimage/vae/__init__.py" '"""VAE encode/decode — may import engine/; engine/ never imports vae/."""
'

write_if_missing "src/divineimage/vae/tiler.py" '"""Tile-boundary deterministic VAE tiler (stub)."""
'

write_if_missing "src/divineimage/vae/encoder.py" '"""VAE encoder (stub)."""
'

write_if_missing "src/divineimage/vae/decoder.py" '"""VAE decoder (stub)."""
'

# harness/
write_if_missing "src/divineimage/harness/__init__.py" '"""Reproducibility harness."""

from divineimage.harness.bit_exact_assert import BitExactAsserter

__all__ = ["BitExactAsserter"]
'

write_if_missing "src/divineimage/harness/manifest.py" '"""ReferenceRun artifact schema — FR-14/FR-15 contract (stub)."""
'

write_if_missing "src/divineimage/harness/determinism.py" '"""Verify-mode determinism orchestration only (stub)."""
'

write_if_missing "src/divineimage/harness/reference_io.py" '"""Reference bundle ingest/export (stub)."""
'

write_if_missing "src/divineimage/harness/bit_exact_assert.py" '"""Self-reference and cross-reference Bit-Exact assertions (stub)."""

from __future__ import annotations

import torch


class BitExactAsserter:
    """Bit-Exact assertion helper."""

    def assert_identical_cpu(self, expected: torch.Tensor, actual: torch.Tensor) -> None:
        """Assert byte-identical CPU tensors (stub — Story 0.3+)."""
        raise NotImplementedError("CPU bit-exact compare lands in Story 0.3+")

    def assert_perceptual_cpu(self, expected: torch.Tensor, actual: torch.Tensor) -> None:
        """Perceptual compare stub — TODO(M1): threshold = 1 LSB, see architecture Step 2."""
        raise NotImplementedError("Perceptual branch lands at M1 (FR-15)")
'

# profiler/
write_if_missing "src/divineimage/profiler/__init__.py" '"""Profiler — verify mode JSONL output only."""
'

write_if_missing "src/divineimage/profiler/timings.py" '"""Per-block per-step timings (stub)."""
'

write_if_missing "src/divineimage/profiler/bandwidth.py" '"""H2D / NVMe bandwidth measurement (stub)."""
'

write_if_missing "src/divineimage/profiler/overlap.py" '"""Transfer/compute overlap percentage (stub)."""
'

# models/
write_if_missing "src/divineimage/models/__init__.py" '"""Model graph adapters — JTBD-3 / AD-14."""

__all__ = ["get_adapter"]


def get_adapter(name: str) -> None:
    """Return ModelAdapter for checkpoint name (stub)."""
'

write_if_missing "src/divineimage/models/protocol.py" '"""ModelAdapter protocol and AttentionConfig (AD-7)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

AttentionBackend = Literal["math", "flash_deterministic", "custom"]


@dataclass(frozen=True)
class AttentionConfig:
    backend: AttentionBackend
    deterministic: bool = True


@runtime_checkable
class ModelAdapter(Protocol):
    def attention_config(self) -> AttentionConfig: ...

    def cfg_batch_size(self) -> int: ...

    def block_ids(self) -> tuple[str, ...]: ...
'

write_if_missing "src/divineimage/models/sd15.py" '"""SD 1.5 model adapter — M1 (stub)."""
'

write_if_missing "src/divineimage/models/sdxl.py" '"""SDXL model adapter — M2 (stub)."""
'

write_if_missing "src/divineimage/models/flux.py" '"""Flux.1 dev model adapter — M3 (stub)."""
'

# tests/ — structure only; tier1 test files added in Story 0.2
write_if_missing "tests/conftest.py" '"""Pytest configuration and fixture shim.

tests/utils/     — helper code (gpu_guards, run_mode_helpers); no pytest fixtures in filenames.
tests/fixtures/  — pytest fixture functions (factories.py) and YAML adapter tables.
"""
'

write_if_missing "tests/utils/__init__.py" ""
write_if_missing "tests/utils/gpu_guards.py" '"""GPU availability and VRAM pressure helpers (stub)."""
'

write_if_missing "tests/utils/run_mode_helpers.py" '"""verify_mode and prod_mode fixture helpers (stub)."""
'

write_if_missing "tests/fixtures/factories.py" '"""Pytest fixture factory functions (stub)."""
'

write_if_missing "tests/fixtures/adapters/sd15.yaml" 'model_id: sd15
tier: 1
'
write_if_missing "tests/fixtures/adapters/sdxl.yaml" 'model_id: sdxl
tier: 2
'
write_if_missing "tests/fixtures/adapters/flux.yaml" 'model_id: flux
tier: 3
'

write_if_missing "tests/tier1/conftest.py" '"""Tier1 unit tests — pure functions, no GPU."""
'

write_if_missing "tests/tier2/conftest.py" '"""Tier2 integration tests — single component, mocked CUDA."""
'

write_if_missing "tests/tier3/conftest.py" '"""Tier3 e2e tests — full pipeline, reference artifact match."""
'

# docs/
write_if_missing "docs/adr/ADR-000-adr-protocol.md" '# ADR-000: ADR Protocol

Append-only ADRs; supersede by link.
'
write_if_missing "docs/adr/ADR-001-modified-cut-m0-m3.md" '# ADR-001: Modified Cut M0–M3

Scope cuts for M0–M3 milestones.
'

# gitignore
write_if_missing ".gitignore" '.venv/
__pycache__/
*.py[cod]
.ruff_cache/
.pytest_cache/
references/
*.f16
dist/
*.egg-info/
'

echo "Scaffold complete: src/divineimage/ stub tree generated (idempotent)."
