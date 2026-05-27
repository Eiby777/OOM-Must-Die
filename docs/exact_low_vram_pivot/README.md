# Exact Low VRAM Pivot

This folder is handoff doc for next AI.

Use this as new project north.

Main idea:

```text
Same model.
Same math.
Same seed.
Same prompt.
Same scheduler.
Same final image.
Less VRAM.
More time is OK.
```

Do not make spatial strips the main path.

The strips-based approximate path (overlapping vertical windows) was an early experiment
that was later retired once proper exact techniques (activation paging + chunked full-context
attention) proved viable.

Only documentation retains the record of that path. The codebase is now 100% focused on
the exact-low-vram contract.

## Read order

1. `01_mission.md`
2. `02_terms.md`
3. `03_architecture.md`
4. `04_math_logic.md`
5. `05_no_go_rules.md`
6. `06_test_gates.md`
7. `07_milestones.md`
8. `08_ai_handoff.md`
9. `09_cli_contract.md`
10. `10_frozen_config.md`
11. `11_reference_artifact.md`
12. `12_repo_change_plan.md`
13. `13_decision_log.md`
14. `14_dev_model_ladder.md`
15. `15_progress_log.md`
16. `16_current_state.md`
17. `17_generalizing_to_other_models.md`
18. `18_remaining_work.md`
19. `19_vast_4090_forensic_tracking.md`

## One sentence

OOM Must Die must run full-frame Stable Diffusion 1.5 on low VRAM by moving
weights and activations, not by changing the model.
