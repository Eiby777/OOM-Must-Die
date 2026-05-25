"""Simple stderr progress bar for long-running denoise loops."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass


@dataclass
class StepProgress:
    """Render denoise step progress to stderr."""

    label: str = "denoise"
    stream: object = sys.stderr
    bar_width: int = 24

    _total: int = 0
    _done: int = 0
    _started_at: float = 0.0
    _step_started_at: float = 0.0
    _last_step_elapsed: float = 0.0

    def start(self, total: int) -> None:
        if total <= 0:
            raise ValueError(f"step_progress: total must be positive, got {total}")
        self._total = total
        self._done = 0
        now = time.perf_counter()
        self._started_at = now
        self._step_started_at = now
        self._render(final=False)

    def step_done(self) -> None:
        now = time.perf_counter()
        self._last_step_elapsed = now - self._step_started_at
        self._done += 1
        self._step_started_at = now
        self._render(final=self._done >= self._total)

    def _render(self, *, final: bool) -> None:
        total = self._total
        done = min(self._done, total)
        elapsed = time.perf_counter() - self._started_at
        step_elapsed = self._last_step_elapsed
        filled = 0 if total == 0 else int(self.bar_width * done / total)
        bar = "#" * filled + "-" * (self.bar_width - filled)
        pct = 100.0 * done / total
        if done > 0 and done < total:
            eta_s = elapsed / done * (total - done)
            eta = f" ETA {eta_s:.0f}s"
        elif final:
            eta = f" done in {elapsed:.1f}s"
        else:
            eta = ""
        line = (
            f"{self.label}: [{bar}] {done}/{total} ({pct:5.1f}%)"
            f" last={step_elapsed:.1f}s{eta}"
        )
        if final or not getattr(self.stream, "isatty", lambda: False)():
            print(line, file=self.stream, flush=True)  # type: ignore[arg-type]
            return
        print(f"\r{line}", end="", file=self.stream, flush=True)  # type: ignore[arg-type]
