Vendored as a Forge Neo built-in extension from
https://github.com/kongbai-0421/anima-lora-stage-scheduler at commit
`27434469707ffab884023d565b4626f8d62b5b12`.

The upstream license is preserved in `LICENSE` and `LICENSE_zh.md`.

## Remi changes

- The style stage's window is `0.05`–`1` at Shift 3 with a held (full-strength) curve, instead of upstream's `0.62`–`1` eased triangle (peak `0.86`), which kept none of a style LoRA's look on Anima 2B and 3.8B (`modules/anima_lora_support.stage_window`, `STAGE_DEFAULT_TIMINGS` / `STAGE_DEFAULT_CURVES` in `lib_stage_scheduler/options.py`).
- A template part that blocks the style stage blocks the LoRA from `0` to `0.40` at Shift 3 (`modules/anima_lora_support.stage_ban_window`), not the style window: a style LoRA's look is set in those steps on Anima, and blocking the style window left about half of it. With auto timing, a template that only blocks records (infotext) and shows that window.
