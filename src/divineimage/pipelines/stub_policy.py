"""Stub vs native pipeline resolution for SD 1.5 (FR-10 / Epic 1B)."""

from __future__ import annotations

import os

from divineimage.models.sd15.checkpoint import resolve_sd15_checkpoint


def use_stub_pipeline() -> bool:
    """Explicit stub path for CI tier1/tier2 (`DIVINEIMAGE_USE_STUB=1`)."""
    return os.environ.get("DIVINEIMAGE_USE_STUB", "") == "1"


def resolve_use_stub(
    explicit: bool | None,
    *,
    require_native: bool = False,
) -> bool:
    """Return True for stub pipeline, False for native SD 1.5."""
    if require_native and use_stub_pipeline():
        raise RuntimeError(
            "pipeline: --mode=prod cannot use DIVINEIMAGE_USE_STUB=1; "
            "set DIVINEIMAGE_SD15_CHECKPOINT or pass --checkpoint",
        )
    if explicit is not None:
        if require_native and explicit:
            raise RuntimeError(
                "pipeline: --mode=prod requires native SD 1.5; "
                "unset DIVINEIMAGE_USE_STUB and set DIVINEIMAGE_SD15_CHECKPOINT",
            )
        return explicit
    if use_stub_pipeline():
        return True
    try:
        resolve_sd15_checkpoint()
    except RuntimeError as exc:
        if require_native:
            raise RuntimeError(
                "pipeline: native SD 1.5 requires DIVINEIMAGE_SD15_CHECKPOINT or "
                "--checkpoint (or set DIVINEIMAGE_USE_STUB=1 for stub)",
            ) from exc
        return True
    return False
