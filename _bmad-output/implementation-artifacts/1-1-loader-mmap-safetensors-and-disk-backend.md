# Story 1.1: Loader — mmap Safetensors and DiskBackend

Status: done

## Story

As Eiby,
I want to mmap-read safetensors checkpoints without full materialization,
So that I can stream 24 GB weights without blowing host RAM (FR-1, AD-4).

## Acceptance Criteria

1. **Given** a safetensors checkpoint on disk **When** `loader/safetensors_reader.py` opens it via mmap with DiskBackend Protocol **Then** tensor metadata is accessible without reading full tensor bytes
2. **And** loader RSS growth < 100 MB on a 24 GB checkpoint (smoke test)
3. **And** only `loader/` performs torch.load/save (tier1 boundary test passes)

## Tasks / Subtasks

- [x] Task 1: DiskBackend protocol and MmapDiskBackend (AC: #1)
  - [x] Define `@runtime_checkable` `DiskBackend` Protocol with mmap `read_range`
  - [x] Implement `MmapDiskBackend` context manager over `mmap.mmap`
- [x] Task 2: SafetensorsReader header parse (AC: #1)
  - [x] Parse safetensors header from mmap without materializing tensor payloads
  - [x] Expose `keys()`, `metadata()`, `tensor_info()`, `tensor_data_view()`
- [x] Task 3: Tier1 gates (AC: #1, #3)
  - [x] Add `tests/tier1/test_disk_backend_protocol.py`
  - [x] Add `tests/tier1/test_loader_torch_boundary.py`
- [x] Task 4: RSS smoke test (AC: #2)
  - [x] Add `tests/tier1/test_loader_rss_smoke.py` with sparse 24 GB fixture (`@pytest.mark.slow`)
- [x] Task 5: Validate (AC: #1–#3)
  - [x] Run `uv run pytest tests/tier1/ tests/tier2/ -q`
  - [x] Run `uv run ruff check .`

## Dev Notes

- AD-4: `DiskBackend` Protocol day-1 in `loader/safetensors_reader.py`; `MmapDiskBackend` v1; `IoUringBackend` slots in at M3.
- Safetensors layout: 8-byte LE header length, JSON header, contiguous tensor bytes. `data_offsets` are relative to data section base (`8 + header_len`).
- Metadata-only access = parse header JSON from mmap; do not call `get_tensor` or copy payload bytes.
- RSS smoke: use Linux sparse file (~24 GB) so open + header parse does not resident-allocate tensor bytes.
- Boundary: `torch.load()` / `torch.save()` allowed only under `src/divineimage/loader/` (architecture CUDA boundary table).
- Tier1 imports: `pythonpath = ["tests"]`; no `@pytest.mark.gpu` for loader protocol tests.

### References

- [Source: _bmad-output/planning-artifacts/epics.md#Story 1.1]
- [Source: _bmad-output/planning-artifacts/architecture.md#AD-4]
- [Source: _bmad-output/planning-artifacts/architecture.md#CUDA boundary contract]

## Dev Agent Record

### Agent Model Used

Composer

### Debug Log References

- `memoryview` from mmap must be released before backend close (BufferError on context exit).
- RSS smoke uses sparse 24 GB safetensors; marked `@pytest.mark.slow` to keep default tier1 fast.

### Completion Notes List

- Implemented AD-4 `DiskBackend` Protocol and `MmapDiskBackend` with byte-range `read_range`.
- Added `SafetensorsReader` header parser exposing metadata/tensor info without payload materialization.
- Tier1: protocol tests, AST boundary gate for `torch.load/save`, slow RSS smoke (<100 MB on sparse 24 GB).
- Tier1+tier2 (excluding slow): 36 passed; ruff clean.

### File List

- _bmad-output/implementation-artifacts/1-1-loader-mmap-safetensors-and-disk-backend.md
- _bmad-output/implementation-artifacts/sprint-status.yaml
- src/divineimage/loader/__init__.py
- src/divineimage/loader/safetensors_reader.py
- tests/tier1/test_disk_backend_protocol.py
- tests/tier1/test_loader_torch_boundary.py
- tests/tier1/test_loader_rss_smoke.py
- tests/utils/safetensors_fixtures.py

## Change Log

- 2026-05-23: Marked done after code review
- 2026-05-23: Story 1.1 implemented — mmap safetensors reader, DiskBackend protocol, FR-1 gates
