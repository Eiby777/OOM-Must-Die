# Milestones

## M0: Freeze target

Done when:

```text
one SD 1.5 checkpoint chosen
one scheduler chosen
one prompt set chosen
one seed set chosen
one exact config file exists
strips marked approximate in docs and CLI
```

Do not code SDXL before this.

## M1: Same scheduler path

Done when:

```text
reference and exact path use same scheduler code
scheduler unit parity passes
```

Reason:

Scheduler diff can look like model diff.

## M2: Full latent streaming parity

Done when:

```text
streamed UNet full latent matches resident/full reference
no strips
same latent input
same prompt embeds
same timestep
```

Reason:

Weight streaming must be proven exact before paging.

## M3: Activation pager primitive

Done when:

```text
tensor roundtrip VRAM -> pinned RAM -> VRAM is exact
metadata preserved
tests pass
```

Reason:

Pager is main exact low VRAM tool.

## M4: Page one real skip

Done when:

```text
one UNet skip activation can be paged
consumer output matches no-page path
peak VRAM lower or no higher
```

Reason:

This proves real graph hook works.

## M5: Full SD 1.5 512 exact-low-vram

Done when:

```text
full image generated
reference vs exact-low-vram match
peak VRAM lower
no strips
```

This is first true project success.

## M6: Stress prompts

Status (2026-05-26): **DONE** on RTX 3060 6 GB.

```text
script: scripts/probe_sd15_stress_parity_gate.py
artifact: output/stress_parity_gate_1024_20step/
config: 1024 x 1024, 20 steps, seed 42, max_vram_mb=3500, paging forced on paged side
P0-P5 (frozen prompt set v0): all PASS — latent/image MAE 0 vs reference
peak_allocated_mb ~2846 ref / ~2806 paged; ~17-19 s/step per side
```

Prompt coverage (see `10_frozen_config.md`):

```text
P0 simple object
P1 face
P2 text/sign
P3 architecture
P4 long object across frame
P5 busy scene
```

Not yet in frozen set: dark scene, high contrast scene (optional M6+).

Operational notes from first runs:

```text
OOM if another GPU process holds VRAM — kill competing processes before gate
P0 first attempt produced corrupt reference (NaN PNG) — rerun with --only P0 fixed it
_run_side now del native + gc + empty_cache + synchronize between ref and paged
```

Done when same mode passes for:

```text
face
text/sign
architecture
long object across frame
busy scene
```

Reason:

Avoid lucky single prompt.

## M7: Gold / forensic anchor (cross-machine parity retired)

Status (2026-05-26):

```text
gold + forensic 4090 captured — reproducible on second 4090 (MAE 0 vs old gold)
same-GPU exactness on 3060: DONE (chunked = full SDPA, paging MAE 0)
cross-machine bit-exact: CLOSED as non-goal (Decision D8, Outcome A at unet.conv_in)
```

Done when:

```text
same-GPU lossless path proven  — DONE for SD 1.5 512/1024
forensic evidence documents why cross-machine hash match is not pursued  — DONE
product docs reflect new north star (lossless for all VRAM)  — DONE
```

Optional later: `--init-latent-path` / verify mode MAE vs gold for regression on large GPUs.

## M8: Bigger resolution

Only after M5.

Try:

```text
768
1024
```

Still no strips in exact mode.

If OOM:

```text
page more activations
improve allocator
tile VAE exactly
```

Do not fall back to strips and call it exact.

## M9: SDXL

Status (2026-05-26): **IN PROGRESS** — scaffold started.

```text
done: src/divineimage/models/sdxl/exact_vram_planner.py + tier1 tests
done: SDXLNative accepts ExactVRAMPlan (v_max_bytes → streaming runner)
done: activation paging in SDXLStreamingRunner / block_executor (mirror SD15)
done: tests/tier2/test_sdxl_activation_paging_parity.py (GPU + checkpoint)
done: attention query-chunk wiring in SDXL denoise loop (C4)
done: CLI --memory-mode exact-low-vram --max-vram-mb + reporting for SDXL (C5 + C6)

Major D1 fixes completed (May 2026):
- FP16 weight preference in checkpoint resolution
- Text encoder + VAE eviction in SDXLNative
- UNet up-block topology corrections
- Synchronization before weight eviction
- New unit test for checkpoint resolution

Next: Complete remaining D gates and move to E gates (same-GPU lossless contract at 1024).
```

Only after SD 1.5 exact path is boring.

Need:

```text
multi-shard loader (defer until single-shard exact path works)
SDXL text encoders (already native)
SDXL UNet exact path — paging + chunked attention
larger activation plan (ExactVRAMPlanner — started)
```

