/** Recipe queries, form override capture, and server-checked application onto generation forms. */
import { queryOptions, useMutation } from "@tanstack/react-query"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { queryClient, schemaQuery } from "@/api/queries"
import type { FormTab, ParamValues, Recipe, RecipeApplyResponse, RecipeListResponse, RecipeQuery } from "@/api/types"
import { routeHref } from "@/app/router"
import { errorText } from "@/features/errors/error-text"
import type { PasteEntry, PasteResult } from "@/features/infotext/paste"
import { noteText } from "@/features/queue/queries"
import { deliver } from "@/features/send-to/send-to"
import { i18n, t } from "@/i18n"
import { noteLines } from "@/lib/toast"
import { ensureSchemaLoaded, schemaSettled } from "@/pages/generate/use-form-loader"
import { jsonEqual } from "@/ui/conditions"
import { getFormStore } from "@/ui/form-store"
import { lockNote } from "@/ui/locks"
import { isPersisted } from "@/ui/values"

export type { RecipeQuery }

export type CapturedOverrides = {
  core_patch: ParamValues
  scripts_patch: Record<string, ParamValues>
  count: number
}

export const RECIPES_HREF = routeHref({ name: "queue", query: new URLSearchParams({ view: "recipes" }) })

export const recipeKeys = {
  all: ["recipes"] as const,
  list: (filters: RecipeQuery = {}) => ["recipes", "list", filters] as const,
}

export function refreshRecipes() {
  void queryClient.invalidateQueries({ queryKey: recipeKeys.all })
}

export async function listRecipes(query: RecipeQuery = {}, signal?: AbortSignal): Promise<RecipeListResponse> {
  const data = await api.recipes.list(query, signal)
  return { items: Array.isArray(data?.items) ? data.items : [], total: typeof data?.total === "number" ? data.total : 0 }
}

export const recipesQuery = (query: RecipeQuery = {}) =>
  queryOptions({
    queryKey: recipeKeys.list(query),
    queryFn: ({ signal }) => listRecipes(query, signal),
    staleTime: 15_000,
  })

async function ensureSettledForm(tab: FormTab) {
  const store = getFormStore(tab)
  if (store.getState().revision === 0) ensureSchemaLoaded(store, await queryClient.ensureQueryData(schemaQuery(tab)))
  await schemaSettled(store)
  return store
}

export function captureFormOverrides(tab: FormTab): CapturedOverrides {
  const state = getFormStore(tab).getState()
  const core_patch: ParamValues = {}
  const scripts_patch: Record<string, ParamValues> = {}
  let count = 0

  for (const [owner, ownerValues] of Object.entries(state.values)) {
    const defaults = state.defaults[owner] ?? {}
    const nodes = state.index.inputs.get(owner)
    const diff: ParamValues = {}
    for (const [name, value] of Object.entries(ownerValues)) {
      const node = nodes?.get(name)
      if (node && (!isPersisted(node) || node.persist === false)) continue
      if (!Object.hasOwn(defaults, name) || jsonEqual(value, defaults[name])) continue
      diff[name] = value
      count++
    }
    if (Object.keys(diff).length === 0) continue
    if (owner === "core") Object.assign(core_patch, diff)
    else scripts_patch[owner] = diff
  }

  return { core_patch, scripts_patch, count }
}

export async function captureTabOverrides(tab: FormTab): Promise<CapturedOverrides> {
  await ensureSettledForm(tab)
  return captureFormOverrides(tab)
}

export function countRecipeParams(recipe: Pick<Recipe, "core_patch" | "scripts_patch">): number {
  let total = Object.keys(recipe.core_patch ?? {}).length
  for (const patch of Object.values(recipe.scripts_patch ?? {})) total += Object.keys(patch ?? {}).length
  return total
}

export function recipeHighlights(recipe: Pick<Recipe, "core_patch" | "scripts_patch">, language = i18n.language): string[] {
  const chips: string[] = []
  const core = recipe.core_patch ?? {}
  const sampler = recipe.scripts_patch?.sampler ?? {}
  if (sampler.sampler_name) chips.push(String(sampler.sampler_name))
  if (sampler.steps !== undefined) chips.push(t("{{count}} steps", { count: Number(sampler.steps), lng: language }))
  if (core.cfg_scale !== undefined) chips.push(`CFG ${String(core.cfg_scale)}`)
  if (core.width && core.height) chips.push(`${String(core.width)}×${String(core.height)}`)
  if (core.denoising_strength !== undefined) chips.push(t("denoise {{value}}", { value: String(core.denoising_strength), lng: language }))
  for (const name of Object.keys(recipe.scripts_patch ?? {}).filter((k) => k !== "sampler" && k !== "seed").slice(0, 2)) chips.push(name)
  return chips
}

function patchTargets(patch: Record<string, unknown> | undefined) {
  const out: { target: string; owner: string; name: string; value: unknown }[] = []
  for (const [target, entry] of Object.entries(patch ?? {})) {
    const dot = target.indexOf(".")
    if (target.startsWith("__") || dot <= 0 || !entry || typeof entry !== "object" || !("value" in entry)) continue
    out.push({ target, owner: target.slice(0, dot), name: target.slice(dot + 1), value: (entry as { value: unknown }).value })
  }
  return out
}

export function appliedRecipeValues(
  response: Partial<Pick<RecipeApplyResponse, "patch">>,
  recipe: Pick<Recipe, "core_patch" | "scripts_patch">,
): { core: ParamValues; scripts: Record<string, ParamValues> } {
  const core: ParamValues = {}
  const scripts: Record<string, ParamValues> = {}
  for (const { owner, name, value } of patchTargets(response.patch)) {
    ;(owner === "core" ? core : (scripts[owner] ??= {}))[name] = value
  }
  if (Object.keys(core).length === 0 && Object.keys(scripts).length === 0) return { core: { ...recipe.core_patch }, scripts: structuredClone(recipe.scripts_patch) }
  return { core, scripts }
}

export function conflictOverrides(response: Partial<Pick<RecipeApplyResponse, "patch" | "conflicts">>): string[] {
  const conflicts = response.conflicts
  if (!conflicts || typeof conflicts !== "object" || Array.isArray(conflicts)) return []
  const overridden: string[] = []
  for (const { target, owner, name, value } of patchTargets(response.patch)) {
    const resolved = conflicts[owner === "core" ? name : target]
    if (resolved && typeof resolved === "object" && "value" in resolved && !jsonEqual((resolved as { value: unknown }).value, value)) overridden.push(target)
  }
  return overridden
}

export function applyRecipeEntries(tab: FormTab, core: ParamValues, scripts: Record<string, ParamValues>): Promise<PasteResult> {
  const entries: PasteEntry[] = []
  if (core && Object.keys(core).length > 0) entries.push({ owner: "core", values: core })
  for (const [owner, values] of Object.entries(scripts ?? {})) {
    if (values && Object.keys(values).length > 0) entries.push({ owner, values })
  }
  return entries.length === 0 ? Promise.resolve({ count: 0, locked: [] }) : deliver(tab, entries, {})
}

export function recipeFileName(recipe: Pick<Recipe, "id" | "name">): string {
  const name = recipe.name
    // oxlint-disable-next-line no-control-regex -- control characters are what file systems reject
    .replace(/[\\/:*?"<>|\u0000-\u001f]+/g, "-")
    .replace(/^[\s.-]+|[\s.-]+$/g, "")
  return `${name || recipe.id}.json`
}

export function useApplyRecipe(target?: FormTab) {
  const { t: tr } = useTranslation()
  return useMutation({
    mutationFn: async (recipe: Recipe) => {
      const formTab = target ?? recipe.tab
      const store = (await ensureSettledForm(formTab)).getState()
      const res = await api.recipes.apply(recipe.id, {
        tab: formTab,
        core: store.values.core ?? {},
        scripts: Object.fromEntries(Object.entries(store.values).filter(([k]) => k !== "core")),
      })
      const { core, scripts } = appliedRecipeValues(res, recipe)
      const tab = target ?? res.tab ?? recipe.tab
      const warnings = res.warning_notes ?? res.warnings ?? []
      const applied = await applyRecipeEntries(tab, core, scripts)
      const { index } = getFormStore(tab).getState()
      const inForm = (ref: string) => index.inputs.get(ref.slice(0, ref.indexOf(".")))?.has(ref.slice(ref.indexOf(".") + 1)) ?? false
      const resolved = conflictOverrides(res).filter((ref) => inForm(ref) && !applied.locked.includes(ref))
      return {
        recipe,
        count: Math.max(0, applied.count - resolved.length),
        warnings,
        overridden: lockNote(index, [...applied.locked, ...resolved]),
      }
    },
    onSuccess: ({ recipe, count, warnings, overridden }) => {
      toast.success(tr("Recipe “{{name}}” applied ({{count}} params)", { name: recipe.name, count }), {
        description: noteLines(...warnings.map((w) => noteText(w)), overridden),
      })
    },
    onError: (error) => toast.error(tr("Could not apply recipe"), { description: errorText(error, { 404: tr("The recipe was deleted meanwhile.") }) }),
  })
}
