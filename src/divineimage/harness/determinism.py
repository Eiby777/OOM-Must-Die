"""Verify-mode determinism orchestration — never touches torch flags."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from divineimage.config.determinism import snapshot_determinism_flags
from divineimage.config.run_mode import RunMode, current_mode


@dataclass(frozen=True)
class VerifyContext:
    """Snapshot for tier3 stderr diagnostics."""

    determinism_flags: dict[str, Any]
    paging_state: dict[str, Any]
    first_divergent_step: int | None = None

    def to_failure_report(self) -> dict[str, Any]:
        return {
            "first_divergent_step": self.first_divergent_step,
            "determinism_flags_snapshot": self.determinism_flags,
            "paging_state": self.paging_state,
        }


def build_verify_context(
    *,
    paging_state: dict[str, Any] | None = None,
    first_divergent_step: int | None = None,
) -> VerifyContext:
    """Build verify context from engine step_log fields."""
    return VerifyContext(
        determinism_flags=snapshot_determinism_flags(),
        paging_state=paging_state or {},
        first_divergent_step=first_divergent_step,
    )


def verify_mode_active() -> bool:
    return current_mode is RunMode.VERIFY
