/** Settings editor state, filter/route sync, system queries, views config, and JSON export download. */
import { queryOptions } from "@tanstack/react-query"
import { FileText, type IconComponent, Info, Server } from "@/components/icons"
import { useEffect, useLayoutEffect } from "react"
import { create } from "zustand"
import { api } from "@/api/endpoints"
import { validationErrors } from "@/api/http"
import { keys, queryClient } from "@/api/queries"
import { currentRoute, navigate } from "@/app/router"
import { failureText, validationText } from "@/features/errors/error-text"
import { downloadJson } from "@/lib/download"
import { createFormStore, type FormStore } from "@/ui/form-store"
import type { GroupNode, SettingNode, SettingsSchema, ValidationError } from "@/ui/schema"
import { exportSettings, FILTER_MODES, type FilterMode, settingInputs, unsavedKeys } from "./settings-model"

export type SettingsView = "settings" | "server" | "sysinfo" | "licenses"
export const SYSTEM_VIEWS: { id: Exclude<SettingsView, "settings">; label: string; icon: IconComponent }[] = [
  { id: "server", label: "Server and models", icon: Server },
  { id: "sysinfo", label: "System info", icon: Info },
  { id: "licenses", label: "Licenses", icon: FileText },
]

export const serverStatusQuery = queryOptions({ queryKey: ["server", "status"], queryFn: ({ signal }) => api.system.status(signal), staleTime: 10_000 })
export const loadedModelsQuery = queryOptions({ queryKey: ["server", "loaded-models"], queryFn: ({ signal }) => api.system.loadedModels(signal), staleTime: 0 })
export const hashProgressQuery = queryOptions({
  queryKey: ["server", "hashes"],
  queryFn: ({ signal }) => api.system.hashStatus(signal),
  refetchInterval: (q) => (q.state.data?.running ? 1000 : false),
})

export const SETTINGS_OWNER = "settings"
export const SETTINGS_FORM = "settings"
export const settingsForm: FormStore = createFormStore(SETTINGS_FORM, { persistDrafts: false })

type Notice = { restart: string[]; reload: string[] }
type SettingsEditorState = {
  schema: SettingsSchema | null
  saved: Record<string, unknown>
  inputs: ReadonlyMap<string, SettingNode>
  applying: boolean
  notice: Notice
  dismissNotice: () => void
}

export const useSettingsEditor = create<SettingsEditorState>()((set) => ({
  schema: null, saved: {}, inputs: new Map(), applying: false, notice: { restart: [], reload: [] },
  dismissNotice: () => set({ notice: { restart: [], reload: [] } }),
}))

export const editorValues = (): Record<string, unknown> => settingsForm.getState().values[SETTINGS_OWNER] ?? {}

export function pendingChanges(): Record<string, unknown> {
  const { saved, inputs } = useSettingsEditor.getState()
  const values = editorValues()
  return Object.fromEntries(unsavedKeys(values, saved, new Set(inputs.keys())).map((k) => [k, values[k]]))
}

export function syncSchema(schema: SettingsSchema) {
  const editor = useSettingsEditor.getState()
  if (editor.schema === schema) return
  const prev = editorValues()
  const keep = editor.schema ? unsavedKeys(prev, editor.saved) : []
  const nodes = settingInputs(schema)
  const layout: GroupNode = { type: "group", children: nodes }
  const errors = settingsForm.getState().errors[SETTINGS_OWNER] ?? {}
  settingsForm.getState().load([{ owner: SETTINGS_OWNER, layout, defaults: { ...schema.values, ...schema.defaults } }])
  const values: Record<string, unknown> = {}
  for (const node of nodes) values[node.name] = schema.values[node.name] ?? node.default ?? null
  for (const k of keep) if (Object.hasOwn(values, k)) values[k] = prev[k]
  settingsForm.setState((s) => ({
    values: { ...s.values, [SETTINGS_OWNER]: { ...s.values[SETTINGS_OWNER], ...values } },
    errors: { [SETTINGS_OWNER]: Object.fromEntries(Object.entries(errors).filter(([k]) => keep.includes(k))) },
  }))
  useSettingsEditor.setState({ schema, saved: { ...schema.values }, inputs: new Map(nodes.map((n) => [n.name, n])) })
}

export function discardChanges(only?: readonly string[]) {
  const { saved } = useSettingsEditor.getState()
  const next: Record<string, unknown> = {}
  for (const k of only ?? Object.keys(editorValues())) if (Object.hasOwn(saved, k)) next[k] = saved[k]
  settingsForm.getState().setValues(SETTINGS_OWNER, next)
  settingsForm.getState().clearErrors()
}

export const stageValues = (values: Record<string, unknown>) => settingsForm.getState().setValues(SETTINGS_OWNER, values)

export type ApplyResult = { applied: string[]; errors: ValidationError[]; message?: string }

export async function applyChanges(): Promise<ApplyResult> {
  const changes = pendingChanges()
  const names = Object.keys(changes)
  if (!names.length) return { applied: [], errors: [] }
  const { saved: before, inputs } = useSettingsEditor.getState()
  const prev = Object.fromEntries(names.map((k) => [k, before[k]]))
  useSettingsEditor.setState({ applying: true })
  settingsForm.getState().clearErrors()
  useSettingsEditor.setState((s) => ({ saved: { ...s.saved, ...changes } }))
  queryClient.setQueryData<SettingsSchema>(keys.options, (d) => (d ? { ...d, values: { ...d.values, ...(changes as SettingsSchema["values"]) } } : d))
  try {
    const schema = await api.patchOptions(changes)
    queryClient.setQueryData(keys.options, schema)
    const restart = names.filter((k) => inputs.get(k)?.needs_restart)
    const reload = names.filter((k) => inputs.get(k)?.needs_reload_ui && !inputs.get(k)?.needs_restart)
    if (restart.length || reload.length) {
      useSettingsEditor.setState((s) => ({ notice: { restart: [...new Set([...s.notice.restart, ...restart])], reload: [...new Set([...s.notice.reload, ...reload])] } }))
    }
    return { applied: names, errors: [] }
  } catch (err) {
    const errors = (validationErrors(err) ?? []).filter((e) => e.owner === SETTINGS_OWNER)
    useSettingsEditor.setState((s) => ({ saved: { ...s.saved, ...prev } }))
    queryClient.setQueryData<SettingsSchema>(keys.options, (d) => (d ? { ...d, values: { ...d.values, ...(prev as SettingsSchema["values"]) } } : d))
    if (errors.length) settingsForm.getState().setErrors(errors.map((e) => ({ ...e, owner: SETTINGS_OWNER })))
    return { applied: [], errors, message: errors.length ? validationText(errors) : failureText(err) }
  } finally {
    useSettingsEditor.setState({ applying: false })
    void queryClient.invalidateQueries({ queryKey: keys.options })
    void queryClient.invalidateQueries({ queryKey: keys.app })
  }
}

export function downloadSettings(all: boolean) {
  const { saved, schema } = useSettingsEditor.getState()
  const now = new Date()
  const day = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`
  downloadJson(exportSettings(saved, schema?.defaults, { all }), `remi-settings-${day}.json`)
}

// ── Filter state & route synchronization ─────────────────────────────────────

type UrlFilters = { q: string | null; filter: string | null }
type SettingsFiltersState = { query: string; mode: FilterMode; written: UrlFilters }

export const INITIAL_FILTERS: SettingsFiltersState = { query: "", mode: "all", written: { q: null, filter: null } }
export const useSettingsFilters = create<SettingsFiltersState>()(() => INITIAL_FILTERS)
export const setSettingsQuery = (query: string) => useSettingsFilters.setState({ query })
export const setSettingsMode = (mode: FilterMode) => useSettingsFilters.setState({ mode })
export const parseMode = (value: string | null | undefined): FilterMode => (FILTER_MODES.includes(value as FilterMode) ? (value as FilterMode) : "all")
export const filtersToUrl = (query: string, mode: FilterMode): UrlFilters => ({ q: query.trim() ? query : null, filter: mode === "all" ? null : mode })

export function withFilters(params: URLSearchParams | undefined, values: UrlFilters): URLSearchParams {
  const next = new URLSearchParams(params)
  for (const [k, v] of Object.entries(values)) { if (v === null) next.delete(k); else next.set(k, v) }
  return next
}

export function adoptFromUrl(state: SettingsFiltersState, url: UrlFilters): Partial<SettingsFiltersState> | null {
  if (url.q === state.written.q && url.filter === state.written.filter) return null
  const patch: Partial<SettingsFiltersState> = { written: url }
  if (url.q !== null && url.q !== state.written.q) patch.query = url.q
  if (url.filter !== null && url.filter !== state.written.filter) patch.mode = parseMode(url.filter)
  return patch
}

export function useSyncFiltersWithRoute(urlQuery: string | null, urlFilter: string | null) {
  const query = useSettingsFilters((s) => s.query)
  const mode = useSettingsFilters((s) => s.mode)
  useLayoutEffect(() => {
    const patch = adoptFromUrl(useSettingsFilters.getState(), { q: urlQuery, filter: urlFilter })
    if (patch) useSettingsFilters.setState(patch)
  }, [urlQuery, urlFilter])
  useEffect(() => {
    const values = filtersToUrl(query, mode)
    if (values.q === urlQuery && values.filter === urlFilter) return
    const timer = setTimeout(() => {
      const route = currentRoute()
      if (route.name !== "settings") return
      useSettingsFilters.setState({ written: values })
      const params = withFilters(route.query, values)
      params.delete("section")
      navigate({ name: "settings", query: params.size > 0 ? params : undefined }, { replace: true })
    }, values.q === urlQuery ? 0 : 250)
    return () => clearTimeout(timer)
  }, [query, mode, urlQuery, urlFilter])
}
