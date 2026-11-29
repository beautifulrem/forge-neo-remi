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
import { layoutStorageKey } from "@/components/ui/resizable"
import { DRAWER_WIDTH, TREE_WIDTH, useNetworksUi } from "@/features/networks/store"
import { useLocale } from "@/i18n"
import { ACCENTS, DENSITIES, serverTheme, useAppearance } from "@/lib/theme"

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
