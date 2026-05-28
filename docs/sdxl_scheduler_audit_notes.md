# SDXL Scheduler Audit Notes (M9 / F1)

## Current State

- Native SDXL uses `divineimage.models.sdxl.scheduler.DDIMScheduler` (custom simplified implementation).
- It is initialized with defaults that aim to match diffusers SDXL (scaled_linear betas, steps_offset=1, etc.).

## Key Observations from Probes

- In the E2 20-step single-prompt validation and the serious E3/E4 20-step stress run, we achieved **MAE 0.0000** between the "reference" path (using the native scheduler) and the "paged" path (also using the same native scheduler).

- This means the native scheduler is internally consistent.

- However, we have not yet done a direct apples-to-apples comparison of the native scheduler math against `diffusers.DDIMScheduler` configured for SDXL on the same inputs.

## Open Questions for F1

- How close is our native DDIM step() implementation to diffusers' when using equivalent beta schedules?
- Do we want the "reference" path in future tests to be able to use the diffusers scheduler for even fairer E2E comparisons?
- Is the current native scheduler "good enough" for the lossless claim (since both sides use it), or do we eventually want to align it more closely or replace it?

## Recommendation (for M9 closure)

For the immediate M9 goals, the current native scheduler is acceptable because:
- The core claim is that the *memory techniques* (streaming + paging + chunking) preserve the math of whatever scheduler is used.
- Both sides of our parity comparisons (reference vs paged) use the same scheduler.

A deeper scheduler audit / alignment can be done in a follow-up if higher fidelity to diffusers is desired later.

This note is to capture the current understanding after the E gates work.
