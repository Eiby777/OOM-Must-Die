"""Story 1.7: SD 1.5 ModelAdapter contract."""

from divineimage.models import get_adapter
from divineimage.models.protocol import AttentionConfig, ModelAdapter
from divineimage.models.sd15 import MODEL_ID, SD15Adapter


def test_sd15_attention_config_uses_math_sdp() -> None:
    cfg = SD15Adapter().attention_config()
    assert cfg == AttentionConfig(backend="math", deterministic=True)
    assert cfg.backend == "math"
    assert cfg.deterministic is True


def test_sd15_cfg_batch_size_is_two() -> None:
    assert SD15Adapter().cfg_batch_size() == 2


def test_sd15_block_ids_cover_full_unet_graph() -> None:
    block_ids = SD15Adapter().block_ids()
    assert block_ids[0] == "unet.conv_in"
    assert block_ids[-1] == "unet.conv_out"
    assert block_ids == (
        "unet.conv_in",
        "unet.down.0",
        "unet.down.1",
        "unet.down.2",
        "unet.down.3",
        "unet.mid",
        "unet.up.0",
        "unet.up.1",
        "unet.up.2",
        "unet.up.3",
        "unet.conv_out",
    )
    assert len(set(block_ids)) == len(block_ids)


def test_get_adapter_sd15_returns_working_adapter() -> None:
    adapter = get_adapter(MODEL_ID)
    assert adapter is not None
    assert isinstance(adapter, ModelAdapter)
    assert isinstance(adapter, SD15Adapter)
    assert adapter.block_ids()[3] == "unet.down.2"
