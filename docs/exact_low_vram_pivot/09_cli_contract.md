# CLI Contract

Goal: names must show truth.

## Modes

Use these names or close names.

```text
--memory-mode reference
--memory-mode exact-low-vram
--memory-mode approx-low-vram
```

Current project may already use `--mode prod` and `--strips`.

Keep `prod` vs `verify` for instrumentation.

Do not use `prod` to mean memory mode.

Better split:

```text
--run-mode prod|verify
--memory-mode reference|exact-low-vram|approx-low-vram
```

## Reference mode

Must mean:

```text
full latent
no strips
no approximation
normal full model math
```

May still use native components.

## Exact low VRAM mode

Must mean:

```text
full latent
no strips
same model math
memory tricks allowed only if exact
```

Allowed:

```text
weight streaming
activation paging
CLIP eviction after encode
VAE exact tiling only if proven
```

## Approx low VRAM mode

Must mean:

```text
strips or windows allowed
not pixel-perfect contract
quality measured
```

CLI should warn or doc says:

```text
approx-low-vram may differ from reference
```

## Bad CLI states

Reject:

```text
--memory-mode exact-low-vram --strips
```

Because strips are not exact.

Reject or warn:

```text
--pixel-perfect --memory-mode approx-low-vram
```

## `--max-vram-mb` behavior (implemented)

Split by memory mode:

```text
reference / exact-low-vram  → ExactVRAMPlanner (no strips)
approx-low-vram / --strips    → strip window auto-tune (implies strips)
```

Exact planner output fields:

```text
attention_query_chunk_size  (None = full SDPA if resolution fits budget)
page_activations            (exact-low-vram only; False if budget has headroom)
estimated_peak_mb
```

Reject:

```text
--memory-mode exact-low-vram --strips
--memory-mode reference --strips
```

Example with budget:

```bash
uv run divineimage generate \  # (transitorio; nombre oficial OOM Must Die)
  --model sd15 \
  --mode prod \
  --memory-mode exact-low-vram \
  --max-vram-mb 3500 \
  --width 512 --height 512 --steps 20 \
  --prompt "a red cube on a wooden table" \
  --seed 42 \
  --checkpoint "$DIVINEIMAGE_SD15_CHECKPOINT" \
  --reference ./out/exact_budget
```

## Example commands

Reference:

```bash
uv run divineimage generate \  # (transitorio; nombre oficial OOM Must Die)
  --model sd15 \
  --run-mode verify \
  --memory-mode reference \
  --prompt "a red cube" \
  --seed 42 \
  --checkpoint "$DIVINEIMAGE_SD15_CHECKPOINT" \
  --reference ./out/reference
```

Exact low VRAM:

```bash
uv run divineimage generate \  # (transitorio; nombre oficial OOM Must Die)
  --model sd15 \
  --run-mode verify \
  --memory-mode exact-low-vram \
  --prompt "a red cube" \
  --seed 42 \
  --checkpoint "$DIVINEIMAGE_SD15_CHECKPOINT" \
  --reference ./out/exact_low_vram
```

Approx:

```bash
uv run divineimage generate \  # (transitorio; nombre oficial OOM Must Die)
  --model sd15 \
  --run-mode prod \
  --memory-mode approx-low-vram \
  --strips \
  --max-vram-mb 4000 \
  --prompt "a red cube" \
  --seed 42 \
  --checkpoint "$DIVINEIMAGE_SD15_CHECKPOINT" \
  --reference ./out/approx
```

