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

## M7: 24 GB reference compare

Status (2026-05-26, after forensic 4090 capture):

```text
gold reference captured on RTX 4090 (project anchor)
4090 forensic re-run reproduces gold bit-exact (MAE 0)
same-GPU exactness on 3060: DONE (chunked = full SDPA, paging MAE 0)
cross-GPU vs gold: NOT DONE — init_latent differs at seed=42; UNet drifts with pinned inputs
```

Done when:

```text
cross-GPU parity vs gold meets final pixel contract, OR
product accepts documented cross-GPU tolerance with evidence
```

Next: portable init_latent / CPU RNG; pinned step-0 UNet MAE study (`probe_sd15_forensic_pinned_step0.py`).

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

