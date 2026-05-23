# Story 1.5: Engine Streams — Triple Buffer and Tier Transport

Status: review

## Story

As Eiby,
I want triple-buffered CUDA streams and tier transport,
So that compute, H2D, and free overlap (FR-5, AD-2, AD-5).

## Acceptance Criteria

1. **Given** block pools from Story 1.4 **When** stream + tier_transport modules are implemented **Then** only `stream_orchestrator.py` creates cuda Streams
2. **And** only `tier_transport/` performs non_blocking copies and Event.record
3. **And** activation_pager **requests** eviction; tier_transport **executes** move and updates Residency
4. **And** `test_tier_transport_mocked.py` and `test_stream_pool.py` pass
5. **And** `test_cuda_boundaries.py` grep scan passes

## Tasks / Subtasks

- [x] Task 1: Stream pool + orchestrator (AC: #1)
  - [x] `StreamOrchestrator.create_pool()` triple-buffer streams
  - [x] `StreamPool.stream_for(StreamRole)`
- [x] Task 2: Tier transport (AC: #2, #3)
  - [x] `TransferRequest` types + `TierTransport.execute()`
  - [x] `vram_pinned`, `pinned_disk`, `vram_disk` legs with non_blocking + Event.record
- [x] Task 3: Pager vs transport split (AC: #3)
  - [x] `ActivationPager.request_eviction()` (request only)
  - [x] `EvictionCoordinator` + `PrefetchCoordinator`
- [x] Task 4: Boundary + tier tests (AC: #4, #5)
  - [x] `tests/tier1/test_cuda_boundaries.py`
  - [x] `tests/tier2/test_stream_pool.py`
  - [x] `tests/tier2/test_tier_transport_mocked.py`
- [x] Task 5: Validate (AC: #1–#5)
  - [x] Run `uv run pytest tests/tier1/ tests/tier2/ -q -m "not slow"`
  - [x] Run `uv run ruff check .`

## Dev Notes

- AD-5: D2H stream + event sync contract starts here; full overlap metrics land in profiler stories.
- Pager requests eviction; transport executes move and updates `Block.residency`.
- PrefetchCoordinator reads Schedule load steps; does not read Schedule inside tier_transport.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 1.5]
- [Source: _bmad-output/planning-artifacts/architecture.md#CUDA boundary contract]

## Dev Agent Record

### Agent Model Used

Composer

### Completion Notes List

- Implemented triple-buffer `StreamPool` via sole `StreamOrchestrator` CUDA stream factory.
- Added tier transport router with vram↔pinned↔disk legs; async copy + event record isolated to tier_transport/.
- ActivationPager emits TransferRequest only; TierTransport/EvictionCoordinator execute residency updates.

### File List

- _bmad-output/implementation-artifacts/1-4-engine-core-blocks-pools-and-v-max-policy.md
- _bmad-output/implementation-artifacts/1-5-engine-streams-triple-buffer-and-tier-transport.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/engine/streams/*.py
- src/divineimage/engine/tier_transport/*.py
- tests/tier1/test_cuda_boundaries.py
- tests/tier2/test_stream_pool.py
- tests/tier2/test_tier_transport_mocked.py

## Change Log

- 2026-05-23: Story 1.5 implemented — triple-buffer streams and tier transport
