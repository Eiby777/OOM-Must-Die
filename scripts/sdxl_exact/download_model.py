"""Download SDXL base diffusers layout from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id",
        default="stabilityai/stable-diffusion-xl-base-1.0",
    )
    parser.add_argument("--local-dir", type=Path, required=True)
    parser.add_argument("--hf-token", required=True)
    args = parser.parse_args()

    local_dir = args.local_dir.expanduser().resolve()
    local_dir.mkdir(parents=True, exist_ok=True)

    snapshot_download(
        repo_id=args.model_id,
        local_dir=str(local_dir),
        token=args.hf_token,
        local_dir_use_symlinks=False,
    )

    for component in ("unet", "vae", "text_encoder", "text_encoder_2"):
        if not (local_dir / component / "config.json").is_file():
            raise RuntimeError(
                f"download_model: missing {component}/config.json under {local_dir}",
            )

    print(f"download_model: ready at {local_dir}")


if __name__ == "__main__":
    main()
