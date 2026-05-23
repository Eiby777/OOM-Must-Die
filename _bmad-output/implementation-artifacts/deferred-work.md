# Deferred Work

## Deferred from: code review of 0-1-bootstrap-project-with-uv-and-scaffold.md (2026-05-23)

- `probe.py` lacks `ProbeCallback` protocol signature — M1 gate per architecture, not required for M0+ bootstrap
- No tier1 test files yet; `pytest` collects zero tests — Story 0.2 scope
- Missing `.pre-commit-config.yaml` — Meta-3 tooling, not in Story 0.1 acceptance criteria

## Deferred from: code review of 0-2-blocking-tier1-test-stubs.md (2026-05-23)

- `defaults.py` TIER_* constants ahead of Story 0.3 — aligns with architecture example usage
- Skip guard when `references/` exists but is empty — tier3 concern, not tier1
- `from`-import stale binding risk for `current_mode` patch — address when tier2/3 adopt fixtures
