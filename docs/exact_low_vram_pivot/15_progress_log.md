# Progress Log

## 2026-05-25

Real SD 1.5 probe on RTX 3060 Laptop 6 GB.

### What now works

SD 1.5 full-frame, no strips:

```text
512 x 512, 1-2 steps: works
768 x 768, 1 step: works after chunked attention
1024 x 1024, 1 step: works after chunked attention
1024 x 1024, 4 steps: works after chunked attention
```

### Important result

Old 768 reference failed:

```text
OOM in self-attention
tried to allocate about 5.06 GiB
```

Reason:

```text
PyTorch MATH SDPA materialized full QK attention matrix
```

Fix:

```text
chunk queries
keep full key/value context
do not use strips
```

This keeps attention global.

This is exact-path idea.

### Measured probes

512, reference, 1 step:

```text
peak_allocated_mb ~= 2616
peak_reserved_mb ~= 2694
```

768, chunked attention, no activation paging, 1 step:

```text
peak_allocated_mb ~= 2147
peak_reserved_mb ~= 2638
```

768, chunked attention + activation paging, 1 step:

```text
peak_allocated_mb ~= 2090
peak_reserved_mb ~= 2638
```

1024, chunked attention, no activation paging, 1 step:

```text
peak_allocated_mb ~= 3069
peak_reserved_mb ~= 4564
```

1024, chunked attention + activation paging, 1 step:

```text
peak_allocated_mb ~= 2994
peak_reserved_mb ~= 4564
```

1024, chunked attention + activation paging, 4 steps:

```text
peak_allocated_mb ~= 2995
peak_reserved_mb ~= 4564
```

### Exactness checks

Reference chunked vs activation paging:

```text
512, 1-2 steps: latent MAE 0, image MAE 0
768, 1 step: latent MAE 0, image MAE 0
1024, 1 step: latent MAE 0, image MAE 0
```

### Current caveat

Chunked attention may not be byte-identical to PyTorch full MATH SDPA on a large GPU.

It is mathematically same full-context attention.

Need later cross-reference:

```text
24 GB full MATH SDPA
vs
6 GB chunked SDPA
final image pixels
```

If drift exists, project can still use chunked attention as exact-low-VRAM internal reference,
but product claim against stock big-GPU PyTorch must be measured.

### Next work

1. Add CLI width/height flags.
2. Add `--memory-mode exact-low-vram` probe test for 1024 smoke.
3. Make attention chunk size configurable by CLI/config.
4. Replace sync page copies with event-correct async copies later.
5. Measure 20 steps at 512 and 1024.

