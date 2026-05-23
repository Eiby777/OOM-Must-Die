"""Runtime-checkable ModelAdapter protocol gate."""

from divineimage.models import get_adapter
from divineimage.models.protocol import AttentionConfig, ModelAdapter


class _CompleteAdapter:
    def attention_config(self) -> AttentionConfig:
        return AttentionConfig(backend="math")

    def cfg_batch_size(self) -> int:
        return 2

    def block_ids(self) -> tuple[str, ...]:
        return ("unet.down.0", "unet.mid", "unet.up.0")


def test_complete_adapter_satisfies_protocol() -> None:
    adapter = _CompleteAdapter()
    assert isinstance(adapter, ModelAdapter)


def test_get_adapter_sd15_satisfies_protocol() -> None:
    adapter = get_adapter("sd15")
    assert isinstance(adapter, ModelAdapter)


def test_incomplete_adapter_rejected() -> None:
    class _IncompleteAdapter:
        def attention_config(self) -> AttentionConfig:
            return AttentionConfig(backend="math")

    assert not isinstance(_IncompleteAdapter(), ModelAdapter)
