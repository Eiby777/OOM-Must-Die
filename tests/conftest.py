"""Pytest configuration and fixture shim.

tests/utils/     — helper code (gpu_guards, run_mode_helpers); no pytest fixtures in filenames.
tests/fixtures/  — pytest fixture functions (factories.py) and YAML adapter tables.
"""

import pytest
import torch

pytest_plugins = ["utils.run_mode_helpers"]


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "gpu: requires CUDA GPU")
    config.addinivalue_line("markers", "reference: tier3 reference artifact comparison")
    config.addinivalue_line("markers", "slow: long-running integration test")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    references_root = config.rootpath / "references"
    for item in items:
        if "gpu" in item.keywords and not torch.cuda.is_available():
            item.add_marker(
                pytest.mark.skip(reason="CUDA not available"),
            )
        if "reference" in item.keywords and not references_root.exists():
            item.add_marker(
                pytest.mark.skip(reason="references/ not on disk"),
            )
