Vendored as a Forge Neo built-in extension from
https://github.com/kongbai-0421/anima-artist-scheduled-mixer at commit
`8637381adb24c5f70fbe9f58719a9639033eab16`.

The upstream license is preserved in `LICENSE` and `LICENSE_zh.md`.

## Remi changes

- A row without a curve (API) holds, as a new panel row does, instead of upstream's Smooth, which starts from zero: a Style row on Smooth kept 0.09 of wlop's look on Anima 2B, on Hold all of it (`_normalize_rows`).
