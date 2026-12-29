/** Model-bar wiring: option writes, the UI preset action, and display helpers. */
import { useMutation } from "@tanstack/react-query"
import { toast } from "sonner"
import { clientOption } from "@/api/app-options"
import { type LoadFailure, useLoadFailure } from "@/api/load-failure"
import { keys, queryClient } from "@/api/queries"
import { api } from "@/api/endpoints"
import type { Bootstrap, FormTab } from "@/api/types"
import { currentRoute } from "@/app/router"
import { t } from "@/i18n"
import { runAction } from "@/ui/actions"
import { getFormStore } from "@/ui/form-store"
import { failureText } from "@/features/errors/error-text"
import { useActionMutation } from "@/lib/use-action-mutation"

/** Where to download models, VAEs, and text encoders (the Gradio UI's "?" link next to the modules dropdown). */
export const MODULES_HELP_URL = "https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models"

export const MODEL_OPTION_KEYS = {
  checkpoint: "sd_model_checkpoint",
  modules: "forge_additional_modules",
  dtype: "forge_unet_storage_dtype",
  preset: "forge_preset",
} as const

/** Display names of the UI presets (`modules_forge.presets.PresetArch`). */
export const PRESET_LABELS: Record<string, string> = {
  sd: "SD 1.5",
  xl: "SDXL",
  flux: "Flux.1",
  klein: "Flux.2",
  qwen: "Qwen-Image",
  lumina: "Lumina 2",
  zit: "Z-Image Turbo",
  wan: "Wan 2.2",
  anima: "Anima",
  ernie: "ERNIE-Image",
  pid: "PiD",
  krea: "Krea 2",
  qwen21: "Qwen-Image 2.1",
  moss: "Moss-Image",
  flux3: "FLUX.3 Image Klein",
  sd3: "Stable Diffusion 3.5",
}

/** Display labels for extended DiT families not yet in upstream `PresetArch.choices()`. */
const EXTRA_PRESET_LABELS: Record<string, string> = {
  fibo: "Fibo 2.0",
}

export const presetLabel = (id: string) => Object.hasOwn(PRESET_LABELS, id) ? PRESET_LABELS[id]! : Object.hasOwn(EXTRA_PRESET_LABELS, id) ? EXTRA_PRESET_LABELS[id]! : id

/** "model.safetensors [a1b2c3d4]" → "model.safetensors" (the hash is noise in a picker). */
export const checkpointLabel = (title: string) => title.replace(/\s*\[[0-9a-f]{6,}\]$/i, "")

/** The file name of a path ("C:\\x\\vae.safetensors", "/m/vae.safetensors" → "vae.safetensors"). */
export const fileName = (path: string) => path.replace(/\\/g, "/").split("/").pop() ?? path

export { formatOptionalBytes as formatBytes } from "@/lib/format"

/** Optimistically writes options into `keys.app`, rolling back patched keys on failure. */
export function patchOptionsOptimistic(patch: Record<string, unknown>): Promise<unknown> {
  void queryClient.cancelQueries({ queryKey: keys.app }) // an older answer must not flick the picker back
  const before = queryClient.getQueryData<Bootstrap>(keys.app)?.options as Record<string, unknown> | undefined
  const previous = before ? Object.fromEntries(Object.keys(patch).map((k) => [k, before[k]])) : null
  queryClient.setQueryData<Bootstrap>(keys.app, (data) => (data ? { ...data, options: { ...data.options, ...patch } } : data))
  return api
    .patchOptions(patch)
    .catch((error: unknown) => {
      if (previous) {
        queryClient.setQueryData<Bootstrap>(keys.app, (data) => {
          if (!data) return data
          const opts = { ...(data.options as Record<string, unknown>) }
          for (const [k, v] of Object.entries(previous)) {
            if (opts[k] === patch[k]) opts[k] = v
          }
          return { ...data, options: opts as Bootstrap["options"] }
        })
      }
      toast.error(t("Could not change the model settings"), { description: failureText(error) })
      throw error
    })
    .finally(() => void queryClient.invalidateQueries({ queryKey: keys.app }))
}

/** Writes one option with `PATCH /options`, showing the new value at once. */
export function useOptionWrite<T>(key: string) {
  return useMutation({
    mutationKey: ["option", key],
    mutationFn: (value: T) => patchOptionsOptimistic({ [key]: value }),
  })
}

/**
 * Writes `forge_additional_modules` when `next` (file names) differs from the
 * setting. Not tied to a component: a picker that unmounts with a pending
 * selection (its parent popover closed) still saves it.
 */
export function writeModules(next: readonly string[]) {
  const current = clientOption("forge_additional_modules").map(fileName)
  if (next.length === current.length && next.every((name, i) => name === current[i])) return
  void patchOptionsOptimistic({ [MODEL_OPTION_KEYS.modules]: [...next] }).catch(() => {})
}

/** The generation form the preset's form patch applies to: the one on screen, else txt2img. */
function presetForm(): FormTab {
  const route = currentRoute()
  return route.name === "generate" ? route.tab : "txt2img"
}

/**
 * Selects a UI preset with the core `__forge_preset__` action (it switches
 * checkpoint, modules and dtype on the server and returns the form patch);
 * the other forms follow through their schema reload.
 */
export function useApplyPreset() {
  return useMutation({
    mutationKey: ["option", MODEL_OPTION_KEYS.preset],
    mutationFn: async (preset: string) => {
      const tab = presetForm()
      const result = await runAction({ store: getFormStore(tab), tab }, "core", "__forge_preset__", { preset })
      if (!result) throw new Error(t("The preset was not applied"))
      return result
    },
    onSettled: () => {
      void queryClient.invalidateQueries({ queryKey: keys.app })
      void queryClient.invalidateQueries({ queryKey: ["schema"] })
    },
  })
}

/** Rescans checkpoints, VAE, text encoders, and upscalers on the server and waits for cached model lists to refetch. */
export function useRefreshModels() {
  return useActionMutation({
    mutationFn: async () => {
      await api.refreshModels()
      await queryClient.invalidateQueries({ queryKey: keys.models })
    },
    error: () => t("Could not refresh"),
    formatError: failureText,
  })
}

type ModelsQueryState = Parameters<typeof useLoadFailure>[0] & {
  data?: { checkpoints?: readonly unknown[] }
  isSuccess: boolean
}

/**
 * Surfaces a models load failure when there are no checkpoints to show — including when a refetch
 * fails after an earlier empty `checkpoints: []` response (where `useLoadFailure` alone would
 * suppress the error because cached data still exist).
 */
export function useModelsLoadFailure(models: ModelsQueryState): LoadFailure | null {
  const hasCheckpoints = Array.isArray(models.data?.checkpoints) && models.data.checkpoints.length > 0
  return useLoadFailure(hasCheckpoints || models.isSuccess ? models : { ...models, data: undefined })
}
