/** Persisted network browser view state (`remi-networks`) and option invalidation keys. */
import { create } from "zustand"
import { persist } from "zustand/middleware"
import type { GenerateTab } from "@/features/progress/run-controller"
import { type FieldRules, keepEntries, mergeTyped } from "@/lib/persist"

export const SORT_KEYS = ["name", "date", "created", "size", "path"] as const
export type SortKey = (typeof SORT_KEYS)[number]
export const SORT_ORDERS = ["asc", "desc"] as const
export type SortOrder = (typeof SORT_ORDERS)[number]

export const NETWORK_OPTION_KEYS: ReadonlySet<string> = new Set([
  "forge_preset",
  "extra_networks_default_multiplier",
  "lora_preferred_name",
  "extra_networks_hidden_models",
  "extra_networks_show_hidden_directories",
])
export const networksFollowOptions = (keys: readonly string[] | undefined) => !keys || keys.some((key) => NETWORK_OPTION_KEYS.has(key))

export type Surface = "page" | "drawer"
export const VIEW_MODES = ["grid", "list"] as const
export type ViewMode = (typeof VIEW_MODES)[number]
export const CARD_SIZES = ["s", "m", "l"] as const
export type CardSize = (typeof CARD_SIZES)[number]
export type PromptTarget = "positive" | "negative"

export type SurfaceState = {
  kind: string
  view: ViewMode
  size: CardSize
  sort: SortKey | null
  order: SortOrder | null
  tree: boolean
  query: string
  folder: Record<string, string>
  archs: Record<string, string[]>
  compatible: Record<string, boolean>
}

type NetworksUiState = {
  surfaces: Record<Surface, SurfaceState>
  drawerOpen: boolean
  drawerWidth: number
  treeWidth: number
  pageForm: GenerateTab
  target: PromptTarget | null
  update: (surface: Surface, patch: Partial<SurfaceState>) => void
  setKindFilter: <K extends "folder" | "archs" | "compatible">(surface: Surface, key: K, kind: string, value: SurfaceState[K][string] | undefined) => void
  setDrawer: (open: boolean) => void
  setDrawerWidth: (width: number) => void
  setTreeWidth: (width: number) => void
  setPageForm: (tab: GenerateTab) => void
  setTarget: (target: PromptTarget | null) => void
}

type PersistedState = Pick<NetworksUiState, "surfaces" | "drawerOpen" | "drawerWidth" | "treeWidth" | "pageForm">

export const DEFAULT_SURFACE: SurfaceState = { kind: "lora", view: "grid", size: "m", sort: null, order: null, tree: true, query: "", folder: {}, archs: {}, compatible: {} }
export const DRAWER_WIDTH = { min: 360, default: 640 }
export const TREE_WIDTH = { min: 160, max: 480, default: 240 }

const SURFACE_RULES: FieldRules<SurfaceState> = { view: VIEW_MODES, size: CARD_SIZES, sort: [...SORT_KEYS, null], order: [...SORT_ORDERS, null] }
const clampDrawer = (w: number) => Math.max(DRAWER_WIDTH.min, Math.round(w))
const clampTree = (w: number) => Math.min(TREE_WIDTH.max, Math.max(TREE_WIDTH.min, Math.round(w)))

export const useNetworksUi = create<NetworksUiState>()(
  persist(
    (set) => ({
      surfaces: { page: DEFAULT_SURFACE, drawer: { ...DEFAULT_SURFACE, size: "s", tree: false } },
      drawerOpen: false,
      drawerWidth: DRAWER_WIDTH.default,
      treeWidth: TREE_WIDTH.default,
      pageForm: "txt2img",
      target: null,
      update: (surface, patch) => set((s) => ({ surfaces: { ...s.surfaces, [surface]: { ...s.surfaces[surface], ...patch } } })),
      setKindFilter: (surface, key, kind, value) =>
        set((s) => {
          const cur = s.surfaces[surface]
          const map = { ...(cur[key] as Record<string, unknown>) }
          if (value === undefined) delete map[kind]
          else map[kind] = value
          return { surfaces: { ...s.surfaces, [surface]: { ...cur, [key]: map } } }
        }),
      setDrawer: (drawerOpen) => set({ drawerOpen }),
      setDrawerWidth: (width) => set({ drawerWidth: clampDrawer(width) }),
      setTreeWidth: (width) => {
        const next = clampTree(width)
        set((s) => (s.treeWidth === next ? s : { treeWidth: next }))
      },
      setPageForm: (pageForm) => set({ pageForm }),
      setTarget: (target) => set({ target }),
    }),
    {
      name: "remi-networks",
      version: 2,
      partialize: (s) => ({ surfaces: s.surfaces, drawerOpen: s.drawerOpen, drawerWidth: s.drawerWidth, treeWidth: s.treeWidth, pageForm: s.pageForm }),
      migrate: (persisted, version) => {
        const saved = (persisted ?? {}) as Partial<NetworksUiState>
        if (version < 2 && saved.surfaces) {
          for (const surface of Object.values(saved.surfaces) as Partial<SurfaceState>[]) {
            if (surface.sort === "name" && surface.order === "asc") Object.assign(surface, { sort: null, order: null })
          }
        }
        return saved as PersistedState
      },
      merge: (persisted, current) => {
        const saved = mergeTyped(persisted, current)
        const surface = (name: Surface): SurfaceState => {
          const m = mergeTyped(saved.surfaces[name], current.surfaces[name], SURFACE_RULES)
          return {
            ...m,
            folder: keepEntries(m.folder, (v) => typeof v === "string"),
            archs: keepEntries(m.archs, (v): v is string[] => Array.isArray(v) && v.every((a) => typeof a === "string")),
            compatible: keepEntries(m.compatible, (v) => typeof v === "boolean"),
          }
        }
        return {
          ...current,
          ...saved,
          surfaces: { page: surface("page"), drawer: surface("drawer") },
          drawerWidth: clampDrawer(saved.drawerWidth),
          treeWidth: clampTree(saved.treeWidth),
          pageForm: saved.pageForm === "img2img" ? "img2img" : "txt2img",
        }
      },
    },
  ),
)

export const useSurface = (surface: Surface) => useNetworksUi((s) => s.surfaces[surface])
