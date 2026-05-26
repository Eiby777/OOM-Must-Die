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

Done when same mode passes for:

```text
face
text/sign
architecture
long object across frame
busy scene
dark scene
high contrast scene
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

Only after SD 1.5 exact path is boring.

Need:

```text
multi-shard loader
SDXL text encoders
SDXL UNet exact path
larger activation plan
```

