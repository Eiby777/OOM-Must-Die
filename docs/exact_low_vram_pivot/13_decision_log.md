# Decision Log

## D1: Main path is exact, not strips

Decision:

```text
Exact low VRAM is main product path.
Strips are approximate side path.
```

Reason:

```text
Strips change attention context.
Paging does not change math.
```

## D2: Freeze SD 1.5 first

Decision:

```text
Only SD 1.5 512 first.
```

Reason:

```text
Need one win.
SDXL and Flux add too many variables.
```

## D3: More time is acceptable

Decision:

```text
Speed can be bad at first.
Correct and low VRAM first.
```

Reason:

```text
Project value is "works on small GPU".
Optimization can come later.
```

## D4: Same-GPU reference first

Decision:

```text
Compare local reference vs local exact-low-vram before 24 GB compare.
```

Reason:

```text
Different GPU adds kernel/reduction noise.
Same GPU isolates memory manager bugs.
```

## D5: Scheduler must not be a hidden variable

Decision:

```text
Reference and exact path use same scheduler code.
```

Reason:

```text
Different scheduler can cause image drift unrelated to memory.
```

## D6: Tests are gates, not decoration

Decision:

```text
Each change needs parity test.
```

Reason:

```text
Exactness is fragile.
Without gates project will drift into approximate mode.
```

## D7: Budget planner may skip paging when headroom exists

Decision:

```text
--max-vram-mb on exact-low-vram may set page_activations=False
when estimated peak without paging fits the budget.
```

Reason:

```text
Paging adds sync copies; skip it when not needed.
Parity probes must force paging explicitly when testing the pager.
exact-low-vram without --max-vram-mb still always pages.
```

