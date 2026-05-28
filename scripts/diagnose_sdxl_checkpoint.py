#!/usr/bin/env python3
"""
Minimal diagnostic script to check if the SDXL checkpoint can be loaded.
Run this before the heavy parity tests to isolate whether the problem is
in checkpoint detection/loading or in the actual test logic.
"""

import os
import sys
import traceback
from pathlib import Path

import torch

# Add project to path if needed
sys.path.insert(0, str(Path(__file__).parent.parent))

from divineimage.models.sdxl import SDXLAdapter
from divineimage.models.sdxl.native import SDXLNative


def main():
    print("=" * 70)
    print("SDXL Checkpoint Diagnostic")
    print("=" * 70)

    # 1. Check environment variable
    raw_path = os.environ.get("DIVINEIMAGE_SDXL_CHECKPOINT")
    print(f"\n[1] Environment variable DIVINEIMAGE_SDXL_CHECKPOINT:")
    print(f"    Raw value : {raw_path!r}")

    if not raw_path:
        print("    ERROR: Variable is not set!")
        print("    → Make sure you exported it or sourced .env correctly")
        return

    # 2. Resolve the path
    checkpoint_path = Path(raw_path).expanduser().resolve()
    print(f"\n[2] Resolved path:")
    print(f"    {checkpoint_path}")

    # 3. Basic existence checks
    print(f"\n[3] Basic checks:")
    print(f"    Exists as path     : {checkpoint_path.exists()}")
    print(f"    Is a directory     : {checkpoint_path.is_dir()}")

    if not checkpoint_path.exists():
        print("    ERROR: Path does not exist on disk!")
        return

    if not checkpoint_path.is_dir():
        print("    ERROR: Path exists but is a file, not a directory!")
        return

    # 4. Check required diffusers subdirectories
    print(f"\n[4] Required diffusers subdirectories:")
    required_dirs = ["unet", "vae", "text_encoder", "text_encoder_2", "scheduler"]
    all_good = True
    for d in required_dirs:
        subpath = checkpoint_path / d
        exists = subpath.is_dir()
        print(f"    {d:<20}: {'OK' if exists else 'MISSING'}")
        if not exists:
            all_good = False

    if not all_good:
        print("\n    WARNING: Some required directories are missing.")
        print("    The model may still load partially, but native inference will likely fail.")

    # 5. Try to actually load the model (the real test)
    print(f"\n[5] Attempting to load SDXLNative (this may take 10-60+ seconds)...")
    print("    (The machine may become slow/unresponsive during this time)")

    try:
        native = SDXLNative(
            device=torch.device("cuda"),
            adapter=SDXLAdapter(),
            checkpoint=checkpoint_path,
        )
        print("\n    SUCCESS: SDXLNative loaded without errors!")
        print(f"    Model config     : {native.config}")
        print(f"    Device           : {native.device}")

        # Optional: do a tiny forward pass
        print("\n[6] Doing a minimal smoke forward pass (2 steps)...")
        try:
            image, latent, evicted = native.generate(
                prompt="test",
                seed=42,
                num_steps=2,
            )
            print(f"    SUCCESS: Generated image shape = {image.shape}")
            print(f"    Latent shape     = {latent.shape}")
        except Exception as e:
            print(f"    FAILED during generate(): {e}")
            traceback.print_exc()

    except Exception as e:
        print(f"\n    FAILED to load SDXLNative!")
        print(f"    Exception type   : {type(e).__name__}")
        print(f"    Message          : {e}")
        print("\n    Full traceback:")
        traceback.print_exc()

    print("\n" + "=" * 70)
    print("Diagnostic finished.")
    print("=" * 70)


if __name__ == "__main__":
    main()
