/** Mock model loading lifecycle (lazy on next job, immediate on reload, cleared on unload). */
import { bootstrap } from "./fixtures"
import { delay } from "./router"
import { broadcast } from "./socket"

const SELECTION = ["forge_preset", "sd_model_checkpoint", "forge_additional_modules", "forge_unet_storage_dtype"] as const
const selection = () => JSON.stringify(SELECTION.map((k) => (bootstrap.options as Record<string, unknown>)[k] ?? null))
const selected = () => String(bootstrap.options.sd_model_checkpoint ?? "") || "model"

let loaded: { model: string; selection: string } | null = { model: selected(), selection: selection() }

export const loadedModel = (): string | null => loaded?.model ?? null
export const pendingModel = (): string | null => (loaded?.selection === selection() ? null : selected())

async function load(model: string): Promise<void> {
  broadcast({ type: "model.loading", stage: "loading", model })
  await delay(1200)
  loaded = { model, selection: selection() }
  broadcast({ type: "model.loaded", model })
}

export async function loadPendingModel(): Promise<void> {
  const model = pendingModel()
  if (model !== null) await load(model)
}

export async function reloadModel(): Promise<string> {
  await load(selected())
  return selected()
}

export function unloadModel(): void {
  loaded = null
}
