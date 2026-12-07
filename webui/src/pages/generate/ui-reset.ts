/**
 * What "Reset all parameters" clears besides the form (docs/remi-webui/usage.md, "Where Data Is
 * Stored"): the browser's own choices, kept in localStorage — the appearance (theme, density,
 * accent: `remi-appearance`), the language (`remi-locale`) and the pane sizes (Generate's panes,
 * `react-resizable-panels:remi-generate-*`; the networks drawer's and folder tree's widths in
 * `remi-networks`, whose other choices stay).
 *
 * A store's key removed alone would come back with its old state at the next change: each store
 * is set back to its defaults first, then its key removed.
 */
import { create } from "zustand"
import { type RunningJob, useProgress } from "@/api/progress"
import type { Job } from "@/api/types"
import { layoutStorageKey } from "@/components/ui/resizable"
import { DRAWER_WIDTH, TREE_WIDTH, useNetworksUi } from "@/features/networks/store"
import { GENERATE_FORMS, type GenerateTab } from "@/features/progress/run-controller"
import { useLocale } from "@/i18n"
import { ACCENTS, DENSITIES, serverTheme, useAppearance } from "@/lib/theme"
import { resetOwners } from "@/ui/actions"
import { getFormStore } from "@/ui/form-store"

/** Generate's pane groups (`DesktopLayout`): three panes from 72rem, two below. */
export const GENERATE_LAYOUTS = {
  wide: { id: "remi-generate-3", panelIds: ["params", "stage", "history"] },
  medium: { id: "remi-generate-2", panelIds: ["params", "stage"] },
} as const

const PANE_KEYS = Object.values(GENERATE_LAYOUTS).map((layout) => layoutStorageKey(layout.id, layout.panelIds))

/** Bumped by a reset that removed a kept layout: the mounted pane group starts again from its default sizes. */
export const useLayoutEpoch = create<{ epoch: number }>()(() => ({ epoch: 0 }))

function storage(): Storage | null {
  try {
    return typeof localStorage === "undefined" ? null : localStorage
  } catch {
    return null
  }
}

function storedPaneKeys(): string[] {
  const store = storage()
  if (!store) return []
  try {
    return PANE_KEYS.filter((key) => store.getItem(key) !== null)
  } catch {
    return []
  }
}

/** Whether this browser keeps a choice the reset would undo (it then asks first). */
export function hasStoredPreferences(): boolean {
  const appearance = useAppearance.getState()
  const networks = useNetworksUi.getState()
  return (
    appearance.themeChosen ||
    appearance.density !== DENSITIES[0] ||
    appearance.accent !== ACCENTS[0] ||
    useLocale.getState().chosen !== null ||
    networks.drawerWidth !== DRAWER_WIDTH.default ||
    networks.treeWidth !== TREE_WIDTH.default ||
    storedPaneKeys().length > 0
  )
}

/** Back to the defaults: appearance (the server's `--theme`, else dark), language, pane sizes. */
export function resetPreferences() {
  useAppearance.setState({ theme: serverTheme() ?? "dark", themeChosen: false, density: DENSITIES[0], accent: ACCENTS[0] })
  void useAppearance.persist.clearStorage()
  // the shell then activates the server's default language, else the browser's
  useLocale.setState({ chosen: null })
  void useLocale.persist.clearStorage()
  useNetworksUi.getState().setDrawerWidth(DRAWER_WIDTH.default)
  useNetworksUi.getState().setTreeWidth(TREE_WIDTH.default)
  const kept = storedPaneKeys()
  for (const key of kept) {
    try {
      storage()?.removeItem(key)
    } catch {
      // storage blocked: nothing was kept either
    }
  }
  // only a layout that was kept: a remount resets the stage's own state too
  if (kept.length > 0) useLayoutEpoch.setState((s) => ({ epoch: s.epoch + 1 }))
}

/** The running job when this client queued it from a generation form. */
export function useOwnRunningJob(): RunningJob | null {
  return useProgress((s) => (s.running && GENERATE_FORMS.includes(s.owned[s.running.jobId] as GenerateTab) ? s.running : null))
}

/** Jobs ahead of `jobId` in `queued` plus the running job, or null when not queued. */
export function jobsAhead(queued: readonly Job[], jobId: string, running: boolean): number | null {
  const index = queued.findIndex((job) => job.id === jobId)
  return index === -1 ? null : index + (running ? 1 : 0)
}

const PROMPTS = ["prompt", "negative_prompt"]
const filled = (value: unknown) =>
  Array.isArray(value) ? value.length > 0 : typeof value === "string" ? value.trim() !== "" : value !== null && value !== undefined

/** Whether resetting the form would throw away prompt text or source images. */
export function resetLosesWork(tab: GenerateTab): boolean {
  const { values, index } = getFormStore(tab).getState()
  if (PROMPTS.some((name) => filled(values.core?.[name]))) return true
  for (const [owner, inputs] of index.inputs) {
    for (const [name, node] of inputs) {
      if ((node.type === "image" || node.type === "image_list") && filled(values[owner]?.[name])) return true
    }
  }
  return false
}

/** Every owner back to its defaults, with one round of change effects (one conflicts call). */
export function resetForm(tab: GenerateTab) {
  const store = getFormStore(tab)
  resetOwners({ store, tab }, Object.keys(store.getState().defaults))
}

/** The form waiting for the user's reset confirmation, if any. */
export const useResetRequest = create<{ tab: GenerateTab | null }>()(() => ({ tab: null }))

/** The form back to its defaults, and the browser's appearance, language and pane sizes. */
export function resetAll(tab: GenerateTab) {
  resetForm(tab)
  resetPreferences()
}

/** Resets now, or asks first when prompts, images or a kept appearance, language or pane size would be lost. */
export function requestReset(tab: GenerateTab) {
  if (resetLosesWork(tab) || hasStoredPreferences()) useResetRequest.setState({ tab })
  else resetAll(tab)
}
