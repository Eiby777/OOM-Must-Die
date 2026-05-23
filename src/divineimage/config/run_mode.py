"""RunMode enum and current_mode singleton (AD-13)."""

from enum import Enum


class RunMode(Enum):
    """Execution mode: verify (instrumented) or prod (latency-gated)."""

    VERIFY = "verify"
    PROD = "prod"


current_mode: RunMode = RunMode.PROD

