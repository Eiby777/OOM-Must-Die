"""Step progress bar rendering."""

from __future__ import annotations

import io

from divineimage.profiler.step_progress import StepProgress


def test_step_progress_non_tty_prints_lines() -> None:
    stream = io.StringIO()
    progress = StepProgress(label="denoise", stream=stream, bar_width=10)
    progress.start(4)
    progress.step_done()
    progress.step_done()
    progress.step_done()
    progress.step_done()
    output = stream.getvalue()
    assert output.count("\n") == 5
    assert "4/4" in output
    assert "100.0%" in output
