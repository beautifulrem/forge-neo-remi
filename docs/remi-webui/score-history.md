# Independent Scoring History

Independent reviewer agents scored each round against [scorecard.md](scorecard.md) (one reviewer per dimension; live checks used Anima Turbo + a real browser). Acceptance target: `>= 90` on every dimension.

| Dimension | R1 | R2 | R3 | R4 | R5 (final) |
|---|---:|---:|---:|---:|---|
| 1. Gradio removal and architecture | 67 | 89 | 91 | 89 | **99** (rescored after `__refresh__` layering fix) |
| 2. Built-in extension adaptation | 85 | 97 | 96 | 94 | **93** |
| 3. Generation correctness | 82 | 93 | 98 | 98 | **90** |
| 4. Feature completeness (SPA) | 62 | 89 | 87 | 92 | **94** |
| 5. Performance | 75 | 66 | 94 | 86 | **92** |
| 6–7. Visual UX / Accessibility & i18n | — | 80 | 92 | 91 | **92** (lower of the two) |
| 8. Tests and quality gates | 77 | 91 | 97 | 96 | **94** |
| 9. Security | 88 | 81 | 94 | 94 | **97** |
| 10. Documentation and upstream absorption | 73 | 85 | 93 | 96 | **91** (rescored after doc fixes) |

> Round 5 scored at `11921e767`; dimensions 1 and 10 rescored at `8fee2e6f2`. Full reviewer reports are not committed.

## Round 5 Deductions

- **Generation correctness (resolved in `8976d9b70`):** LoRA-dependent Anima checks require test LoRAs (`tools/anima_test_loras.py`, used by `tools/smoke_real.py --features`). Refiner CFG (`>= 1`) now round-trips via `Refiner CFG scale` (`tests/test_refiner_switch.py`, `tests/test_infotext_paste_roundtrip.py`), and prompt-schedule rescaler writes `Anima schedule rescale` (`src35->tgt20@d0.5`), pasting source steps with auto-rescale off (`sd-forge-anima-prompt-rescale/tests/test_remi_params.py`).
- **Gradio removal (dev-only exception):** `tools/record_legacy_ui.py` and `tools/legacy_ui_recordings.py` still run Gradio in an isolated legacy interpreter to capture porting fixtures.
