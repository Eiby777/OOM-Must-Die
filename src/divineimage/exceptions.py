"""Typed exceptions for DivineImage."""


class DivineImageError(Exception):
    """Base exception for DivineImage."""


class VBudgetExceeded(DivineImageError):
    """VRAM budget V_max would be exceeded."""


class BitExactFailure(DivineImageError):
    """Bit-Exact assertion failed."""


class DeterminismViolation(DivineImageError):
    """Determinism contract violated."""


class ManifestMismatch(DivineImageError):
    """Reference manifest metadata does not match expected ingest contract."""

