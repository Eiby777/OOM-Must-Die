# Remaining Work

This is what is still missing to fulfill the full objective.

## Objective

User goal:

```text
small GPU produces same final image as big GPU
no quantization
no distillation
no strips in exact mode
time cost is acceptable
```

## What is already done

```text
SD 1.5 native path exists
weight streaming exists
CLIP eviction exists
activation pager exists
SD 1.5 skip paging integrated
full-context chunked attention integrated
1024 x 1024 SD 1.5 runs on 6 GB without strips
activation paging preserves output vs chunked reference
```

## Biggest missing proof

Need compare against big GPU reference.

Question:

```text
Does chunked full-context attention produce same final image as full PyTorch SDPA?
```

Need Vast.ai run:

```text
same checkpoint
same code commit if possible
same prompt
same seed
same steps
same scheduler
same dtype
full SDPA path
final latent + final image artifact
```

Then local 3060:

```text
chunked attention + activation paging
compare final image
compare final latent if possible
```

If final pixels match:

```text
strong success
```

If not:

```text
measure drift
find first timestep/block where it appears
decide whether product contract allows 8-bit pixel tolerance
```

## Need real `--max-vram-mb` for exact mode

Current:

```text
--max-vram-mb only belongs to strips/approx path
```

Needed:

```text
--memory-mode exact-low-vram --max-vram-mb 3500
```

Should control:

```text
attention query chunk size
activation paging strategy
sequential CFG vs batch CFG
VAE tile size
weight residency
empty_cache boundaries
```

## Need timing reports

Current timings are rough wall-time from commands.

Need per-step profiler:

```text
text encode time
unet step time
attention time
page out time
page in time
weight transfer time
vae decode time
peak allocated
peak reserved
```

Print summary:

```text
step 0: total_ms, peak_mb
step 1: total_ms, peak_mb
...
```

## Need better async paging later

Current page copies are sync.

Reason:

```text
async stream path corrupted restored skip in SD 1.5 integration
```

Future correct async design:

```text
record event on producer compute stream
D2H stream waits for producer event
D2H copy
record copied event
before consumer, H2D stream waits as needed
compute stream waits for H2D completion
```

Do not re-enable async until tests catch corruption.

## Need stronger tests

Add tests:

```text
attention chunked vs full SDPA small tensor
SD 1.5 512 1-step paging vs no-paging
SD 1.5 768 1-step paging vs no-paging
SD 1.5 1024 1-step paging vs no-paging
CLI exact-low-vram rejects strips
CLI exact-low-vram 1024 smoke if checkpoint/GPU available
reference artifact compare
```

Some must be slow/gpu.

## Need image quality check

2 steps looks like noise.

This is normal.

Need run:

```text
512 x 512, 20 steps
512 x 512, 30 steps
1024 x 1024, 20 steps
```

Then inspect output.

If 20-step 512 is still noise:

```text
bug in scheduler/model/VAE/UNet parity
```

## Need scheduler unification

Current risk:

```text
normal path may use diffusers scheduler
strips path uses native scheduler
```

For exact mode:

```text
reference and exact-low-vram must use same scheduler code
```

Long-term:

```text
native scheduler should match diffusers exactly or both paths use diffusers for proof
```

## Need CFG decision

Current exact path can use CFG batch=2.

Low VRAM may need sequential CFG.

Need test:

```text
batch=2 cond/uncond
vs
sequential uncond then cond
```

If not identical:

```text
use batch=2 for exact proof
or document final-pixel tolerance
```

## Need VAE memory plan

At high resolution, VAE decode may become memory spike.

Need exact tiled VAE:

```text
tile decode
overlap if required
prove same output as full decode
```

If exact tiling impossible for VAE due boundary effects:

```text
use full VAE when fits
or document VAE tiling as approximate
```

## Need cleanup before handoff

Generated outputs are gitignored.

Still decide if probe scripts are permanent:

```text
scripts/probe_sd15_inference.py
scripts/probe_sd15_paging_compare.py
```

They are useful now.

Could later move to:

```text
scripts/bench_exact_low_vram.py
scripts/compare_paging_vs_reference.py
```

