"""SDXL adapter and pinned-RAM streaming runtime (Epic 2)."""

from divineimage.models.sdxl.adapter import MODEL_ID, SDXLAdapter
from divineimage.models.sdxl.checkpoint import (
    resolve_sdxl_derived_checkpoint,
    sdxl_checkpoint_env_path,
)
from divineimage.models.sdxl.roofline import (
    expected_overlap_pct,
    within_roofline_tolerance,
)
from divineimage.models.sdxl.streaming import (
    SDXLStreamingRunner,
    StepProfile,
    StreamingRunResult,
    meets_h2d_floor,
)

__all__ = [
    "MODEL_ID",
    "SDXLAdapter",
    "SDXLStreamingRunner",
    "StepProfile",
    "StreamingRunResult",
    "expected_overlap_pct",
    "meets_h2d_floor",
    "resolve_sdxl_derived_checkpoint",
    "sdxl_checkpoint_env_path",
    "within_roofline_tolerance",
]
