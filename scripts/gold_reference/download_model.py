"""Download SD 1.5 diffusers layout from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="runwayml/stable-diffusion-v1-5")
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

    if not (local_dir / "unet" / "config.json").is_file():
        raise RuntimeError(f"download_model: missing unet/config.json under {local_dir}")

    print(f"download_model: ready at {local_dir}")


if __name__ == "__main__":
    main()
