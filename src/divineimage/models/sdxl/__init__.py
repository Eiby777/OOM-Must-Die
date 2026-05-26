"""SDXL adapter, streaming runtime, and native forward (Epic 2 / 2B)."""

from divineimage.models.sdxl.adapter import MODEL_ID, SDXLAdapter
from divineimage.models.sdxl.checkpoint import (
    resolve_sdxl_checkpoint,
    resolve_sdxl_derived_checkpoint,
    sdxl_checkpoint_env_path,
)
from divineimage.models.sdxl.exact_vram_planner import ExactVRAMPlan, plan_exact_vram
from divineimage.models.sdxl.native import SDXLNative, SDXLNativeConfig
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
    "ExactVRAMPlan",
    "MODEL_ID",
    "SDXLAdapter",
    "SDXLNative",
    "SDXLNativeConfig",
    "SDXLStreamingRunner",
    "StepProfile",
    "StreamingRunResult",
    "expected_overlap_pct",
    "meets_h2d_floor",
    "plan_exact_vram",
    "resolve_sdxl_checkpoint",
    "resolve_sdxl_derived_checkpoint",
    "sdxl_checkpoint_env_path",
    "within_roofline_tolerance",
]
