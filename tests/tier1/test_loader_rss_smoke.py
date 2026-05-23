"""FR-1 smoke: mmap open of sparse 24 GB checkpoint keeps RSS growth under 100 MB."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from divineimage.loader.safetensors_reader import MmapDiskBackend, SafetensorsReader
from utils.safetensors_fixtures import write_sparse_safetensors

TWENTY_FOUR_GB = 24 * 1024**3
RSS_LIMIT_MB = 100


def _rss_mb() -> float:
    with Path(f"/proc/{os.getpid()}/status").open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    raise RuntimeError("VmRSS not found in /proc/self/status")


@pytest.mark.slow
def test_loader_rss_growth_under_100mb_on_24gb_sparse_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "sparse_24gb.safetensors"
    write_sparse_safetensors(checkpoint, tensor_bytes=TWENTY_FOUR_GB)
    assert checkpoint.stat().st_size >= TWENTY_FOUR_GB

    before = _rss_mb()
    with SafetensorsReader(MmapDiskBackend(checkpoint)) as reader:
        assert reader.keys() == ("weight",)
        info = reader.tensor_info("weight")
        assert info.shape == (TWENTY_FOUR_GB // 4,)
        assert info.data_offsets == (0, TWENTY_FOUR_GB)
    after = _rss_mb()

    assert after - before < RSS_LIMIT_MB, f"RSS grew by {after - before:.1f} MB"
