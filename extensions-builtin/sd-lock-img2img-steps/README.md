# Lock img2img Steps

Built-in Forge Neo Remi extension that adds a **Lock Sampling Steps** switch to the img2img sampler panel.

## Usage

- Turn **Lock Sampling Steps** on to prevent **Send to img2img**, pasted infotext, reused jobs, presets, or script patches from overwriting img2img's Sampling Steps while still updating all other parameters.
- Manual edits to Sampling Steps still apply and become the new locked value.
- Turn the switch off to restore normal behavior.

## How It Works

The script declares a single parameter, `ui.Toggle("lock", locks="sampler.steps")`, with no processing hooks. While enabled, the frontend form store drops programmatic writes to `sampler.steps` (even before the img2img page has been opened) while allowing direct user edits.

## License

Do whatever you want with this.

As bundled in Forge Neo Remi it is distributed under the repository's AGPL-3.0; the extension ships no license file of its own (see [licensing.md](../../docs/remi-webui/licensing.md)).
