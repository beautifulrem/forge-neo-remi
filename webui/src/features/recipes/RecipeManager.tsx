/** Cross-Model Parameter Recipes Manager: search, filter, JSON import/export, capture, and one-click Apply. */
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { useDeferredValue, useId, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { useClientOption } from "@/api/app-options"
import { api } from "@/api/endpoints"
import type { FormTab, Recipe } from "@/api/types"
import { useRouteParams, useRouteSearch } from "@/app/route-params"
import { ConfirmDialogView } from "@/components/ConfirmDialogView"
import { BookOpen, ClipboardPaste, Download, Pencil, Plus, Trash2, Upload } from "@/components/icons"
import { LoadFailed, QueryState, SkeletonRows } from "@/components/LoadFailed"
import { SearchInput } from "@/components/SearchInput"
import { SearchSelect } from "@/components/SearchSelect"
import { Segmented } from "@/components/Segmented"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { useFilePicker } from "@/components/use-file-picker"
import { errorText } from "@/features/errors/error-text"
import { CATEGORY_LABELS } from "@/features/library/labels"
import { PRESET_LABELS, presetLabel } from "@/features/model-bar/model-options"
import { downloadJson, readJsonFile } from "@/lib/download"
import { useActionMutation } from "@/lib/use-action-mutation"
import { cn } from "@/lib/utils"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import {
  type CapturedOverrides,
  captureTabOverrides,
  countRecipeParams,
  recipeFileName,
  recipeHighlights,
  recipesQuery,
  refreshRecipes,
  useApplyRecipe,
} from "./capture"

const PRIORITY_FAMILIES = ["anima", "qwen21", "flux3", "moss", "fibo"] as const
const FAMILY_IDS = [...PRIORITY_FAMILIES, ...Object.keys(PRESET_LABELS).filter((id) => !(PRIORITY_FAMILIES as readonly string[]).includes(id))] as const
const KNOWN_FAMILIES = new Set<string>(FAMILY_IDS)
const RECIPE_PARAMS = { recipes: "", family: "" }

type RecipeDraft = { name: string; description: string; modelFamily: string; tagsText: string }
const EMPTY_DRAFT: RecipeDraft = { name: "", description: "", modelFamily: "", tagsText: "" }
const parseTags = (text: string) => text.split(",").map((s) => s.trim()).filter(Boolean)

export function RecipeManager() {
  const { t, i18n } = useTranslation()
  const familyFieldId = useId()
  const activePreset = useClientOption("forge_preset")
  const defaultCaptureFamily = KNOWN_FAMILIES.has(activePreset) ? activePreset : ""
  const familyOptions = FAMILY_IDS.map((id) => ({ value: id, label: presetLabel(id) }))
  const filterFamilyOptions = [{ value: "", label: t("All families") }, ...familyOptions]
  const dialogFamilyOptions = [{ value: "", label: t("Any family") }, ...familyOptions]
  const [params, setParams] = useRouteParams(RECIPE_PARAMS)
  const [search, setSearch] = useRouteSearch(params.recipes, (recipes) => setParams({ recipes }))
  const family = params.family
  const nameRef = useRef<HTMLInputElement>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const [dialog, setDialog] = useState<{ kind: "capture" } | { kind: "edit"; recipe: Recipe } | null>(null)
  const [captureTab, setCaptureTab] = useState<FormTab>("txt2img")
  const [captureDraft, setCaptureDraft] = useState<RecipeDraft>(EMPTY_DRAFT)
  const [editDraft, setEditDraft] = useState<RecipeDraft>(EMPTY_DRAFT)
  const [deleting, setDeleting] = useState<Recipe | null>(null)

  const isCapture = dialog?.kind === "capture"
  // An untouched capture follows the active preset. The first edit freezes its defaults.
  const draft = isCapture ? (captureDraft === EMPTY_DRAFT ? { ...EMPTY_DRAFT, modelFamily: defaultCaptureFamily } : captureDraft) : editDraft
  const patchDraft = (patch: Partial<RecipeDraft>) => (isCapture ? setCaptureDraft : setEditDraft)({ ...draft, ...patch })

  const q = useDeferredValue(search.trim())
  const filtered = q !== "" || family !== ""
  const list = useQuery({ ...recipesQuery({ ...(q ? { q } : {}), ...(family ? { model_family: family } : {}) }), placeholderData: keepPreviousData })
  const recipes = list.data?.items ?? []

  const [capture, setCapture] = useState<{ tab: FormTab; overrides?: CapturedOverrides; error?: unknown; retrying?: boolean } | null>(null)
  const captureRequest = useRef(0)
  const readForm = (tab: FormTab, retry = false) => {
    setCaptureTab(tab)
    setCapture((cur) => (retry && cur?.error !== undefined && cur.tab === tab ? { ...cur, retrying: true } : null))
    const req = ++captureRequest.current
    captureTabOverrides(tab).then(
      (overrides) => req === captureRequest.current && setCapture({ tab, overrides }),
      (error: unknown) => req === captureRequest.current && setCapture({ tab, error }),
    )
  }
  const captured = capture?.overrides ?? { core_patch: {}, scripts_patch: {}, count: 0 }

  type SaveRecipePayload =
    | { editId: string; name: string; description: string; tags: string[]; model_family: string | null }
    | { editId?: undefined; name: string; description: string; tags: string[]; model_family: string | null; tab: FormTab; core_patch: CapturedOverrides["core_patch"]; scripts_patch: CapturedOverrides["scripts_patch"] }

  const save = useActionMutation({
    mutationFn: (payload: SaveRecipePayload) => {
      const { editId, ...body } = payload
      return editId ? api.recipes.update(editId, body) : api.recipes.create(body as Parameters<typeof api.recipes.create>[0])
    },
    onSuccess: (_, payload) => { refreshRecipes(); setDialog(null); if (!payload.editId) setCaptureDraft(EMPTY_DRAFT) },
    success: t("Recipe saved"),
    error: t("Could not save recipe"),
  })

  const remove = useActionMutation({
    mutationFn: (id: string) => api.recipes.delete(id),
    onSuccess: () => { refreshRecipes(); setDeleting(null) },
    success: t("Recipe deleted"),
    error: t("Could not delete recipe"),
    errorMap: { 404: t("The recipe was deleted meanwhile.") },
  })

  const apply = useApplyRecipe()

  const handleExport = async () => {
    try {
      const bundle = filtered ? { version: 1, recipes } : await api.recipes.exportRecipes()
      downloadJson(bundle, "remi-recipes.json")
      toast.success(t("Exported {{count}} recipes", { count: bundle.recipes.length }))
    } catch (error) {
      toast.error(t("Could not export the recipes"), { description: errorText(error) })
    }
  }

  const handleImportFile = async (file: File) => {
    const parsed = await readJsonFile(file)
    if (!parsed || typeof parsed !== "object") {
      toast.error(t("Could not import recipes"), { description: t("This file is not a recipes export.") })
      return
    }
    try {
      const bundle = parsed as { recipes?: Partial<Recipe>[] } | Partial<Recipe>[] | Partial<Recipe>
      const items = Array.isArray(bundle) ? bundle : "recipes" in bundle && Array.isArray(bundle.recipes) ? bundle.recipes : [bundle as Partial<Recipe>]
      const res = await api.recipes.importRecipes({ version: 1, recipes: items as Record<string, unknown>[], overwrite: true })
      refreshRecipes()
      toast.success(t("Imported {{count}} recipes ({{updated}} updated)", { count: res.added, updated: res.updated }))
    } catch (error) {
      toast.error(t("Could not import recipes"), { description: errorText(error) })
    }
  }

  const importPicker = useFilePicker((file) => void handleImportFile(file), { accept: "application/json,.json" })

  return (
    <div className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center gap-2">
        <SearchInput
          ref={searchRef}
          value={search}
          onValueChange={setSearch}
          placeholder={t("Search recipes…")}
          aria-label={t("Search recipes…")}
          wrapperClassName="min-w-44 flex-1 sm:max-w-xs"
        />

        <SearchSelect
          size="sm"
          aria-label={t("Model family")}
          className="w-44"
          value={family}
          onValueChange={(value) => setParams({ family: value })}
          options={filterFamilyOptions}
        />

        <div className="ml-auto flex flex-wrap items-center gap-1.5">
          <Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" onClick={importPicker.open}>
            <Upload className="size-3.5" aria-hidden />
            {t("Import JSON")}
          </Button>
          {importPicker.input}
          <Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" disabled={recipes.length === 0} onClick={() => void handleExport()}>
            <Download className="size-3.5" aria-hidden />
            {t("Export JSON")}
          </Button>
          <Button
            size="sm"
            variant="secondary"
            className="h-7 gap-1.5 px-3 text-xs font-medium"
            onClick={() => {
              setDialog({ kind: "capture" })
              readForm(captureTab)
            }}
          >
            <Plus className="size-3.5" aria-hidden />
            {t("Capture from form")}
          </Button>
        </div>
      </div>

      <section className={cn("flex flex-col gap-1", panelClass(0))} aria-label={t("Cross-model parameter recipes")}>
        <div className="flex min-h-8 items-center justify-between">
          <h2 className={panelTitleClass(0)}>
            {t("Cross-model parameter recipes")}
            {list.data ? <span className="ml-2 font-mono text-xs font-normal text-muted-foreground tabular-nums">{recipes.length}</span> : null}
          </h2>
        </div>

        <QueryState query={list} loading={<SkeletonRows count={3} className="py-2" />}>
          {() =>
            recipes.length === 0 ? (
              <div className="flex flex-col items-center gap-2 py-10 text-center">
                <BookOpen className="size-7 text-muted-foreground/45" aria-hidden />
                {filtered ? (
                  <>
                    <p className="text-sm text-muted-foreground">{t("No recipes match")}</p>
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => {
                        setSearch("")
                        setParams({ recipes: "", family: "" })
                        searchRef.current?.focus()
                      }}
                    >
                      {t("Clear filters")}
                    </Button>
                  </>
                ) : (
                  <>
                    <p className="text-sm font-medium">{t("No recipes yet")}</p>
                    <p className="max-w-md text-xs text-balance text-muted-foreground">
                      {t("Capture your current form tweaks as a reusable cross-model recipe, or import one from JSON.")}
                    </p>
                  </>
                )}
              </div>
            ) : (
              <ul className="divide-y divide-border/70">
                {recipes.map((recipe) => {
                  const meta = [recipe.model_family ? presetLabel(recipe.model_family) : null, t(CATEGORY_LABELS[recipe.tab]), t("{{count}} params", { count: countRecipeParams(recipe) })].filter(Boolean)
                  const details = [...recipeHighlights(recipe, i18n.language), ...recipe.capabilities, ...recipe.tags.map((tag) => `#${tag}`)]
                  return (
                    <li key={recipe.id} className="flex flex-wrap items-center gap-x-4 gap-y-2 py-3">
                      <div className="min-w-0 flex-1 basis-64">
                        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                          <span className="truncate text-[0.8rem] font-semibold text-foreground" title={recipe.name}>
                            {recipe.name}
                          </span>
                          <span className="font-mono text-xs text-muted-foreground tabular-nums">{meta.join(" · ")}</span>
                        </div>
                        {recipe.description ? <p className="mt-0.5 truncate text-xs text-muted-foreground" title={recipe.description}>{recipe.description}</p> : null}
                        {details.length > 0 ? <p className="mt-1 truncate font-mono text-[0.6875rem] text-muted-foreground" title={details.join(" · ")}>{details.join(" · ")}</p> : null}
                      </div>

                      <div className="flex shrink-0 items-center gap-1">
                        <Button variant="outline" size="sm" className="h-7 gap-1.5 px-2.5 text-xs" disabled={apply.isPending} onClick={() => apply.mutate(recipe)}>
                          <ClipboardPaste className="size-3.5" aria-hidden />
                          {t("Apply recipe")}
                        </Button>
                        <Button
                          variant="ghost"
                          size="icon-sm"
                          className="size-7 text-muted-foreground hover:text-foreground"
                          aria-label={t("Edit {{name}}", { name: recipe.name })}
                          title={t("Edit")}
                          onClick={() => {
                            setEditDraft({
                              name: recipe.name,
                              description: recipe.description ?? "",
                              modelFamily: recipe.model_family ?? "",
                              tagsText: (recipe.tags ?? []).join(", "),
                            })
                            setDialog({ kind: "edit", recipe })
                          }}
                        >
                          <Pencil className="size-3.5" />
                        </Button>
                        <Button
                          variant="ghost"
                          size="icon-sm"
                          className="size-7 text-muted-foreground hover:text-foreground"
                          aria-label={t("Export this recipe")}
                          title={t("Export this recipe")}
                          onClick={() => downloadJson({ version: 1, recipes: [recipe] }, recipeFileName(recipe))}
                        >
                          <Download className="size-3.5" />
                        </Button>
                        <Button
                          variant="ghost"
                          size="icon-sm"
                          className="size-7 text-muted-foreground hover:text-destructive"
                          aria-label={t("Delete recipe")}
                          title={t("Delete recipe")}
                          onClick={() => setDeleting(recipe)}
                        >
                          <Trash2 className="size-3.5" />
                        </Button>
                      </div>
                    </li>
                  )
                })}
              </ul>
            )
          }
        </QueryState>
      </section>

      <Dialog open={dialog !== null} onOpenChange={(open) => !open && setDialog(null)}>
        <DialogContent className="sm:max-w-lg" initialFocus={nameRef}>
          <DialogHeader>
            <DialogTitle>{isCapture ? t("Capture recipe") : t("Edit {{name}}", { name: dialog?.kind === "edit" ? dialog.recipe.name : "" })}</DialogTitle>
            {isCapture ? (
              <DialogDescription>{capture?.overrides ? t("Captured overrides: {{count}}", { count: captured.count }) : capture?.error ? t("Could not read the form") : t("Reading…")}</DialogDescription>
            ) : null}
          </DialogHeader>
          <form
            className="flex flex-col gap-3"
            onSubmit={(e) => {
              e.preventDefault()
              if (!draft.name.trim() || save.isPending) return
              const common = { name: draft.name.trim(), description: draft.description.trim(), tags: parseTags(draft.tagsText) }
              const model_family = draft.modelFamily.trim() || null
              if (isCapture) {
                if (capture?.overrides) {
                  save.mutate({ ...common, model_family, tab: captureTab, core_patch: captured.core_patch, scripts_patch: captured.scripts_patch })
                }
              } else if (dialog?.kind === "edit") {
                save.mutate({ editId: dialog.recipe.id, ...common, model_family })
              }
            }}
          >
            {isCapture ? (
              <>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-medium">{t("Source form")}</span>
                  <Segmented
                    size="sm"
                    aria-label={t("Source form")}
                    value={captureTab}
                    onValueChange={(v) => readForm(v)}
                    options={(["txt2img", "img2img", "extras"] as const).map((tab) => ({ value: tab, label: t(CATEGORY_LABELS[tab]) }))}
                  />
                </div>
                <div data-capture-result className="h-28">
                  {capture === null ? (
                    <div aria-hidden className="h-full rounded-md bg-background" />
                  ) : capture.error !== undefined ? (
                    <LoadFailed error={capture.error} retrying={capture.retrying} onRetry={() => readForm(captureTab, true)} className="h-full justify-center rounded-md bg-background px-3 py-0" />
                  ) : captured.count === 0 ? (
                    <p className="flex h-full items-center justify-center rounded-md bg-background px-3 text-center text-xs text-muted-foreground">
                      {t("No modified parameters found on {{tab}}.", { tab: t(CATEGORY_LABELS[captureTab]) })}
                    </p>
                  ) : (
                    <div className="-mx-1 h-full overflow-y-auto px-1">
                      <pre className="min-h-full rounded-md bg-background p-2 font-mono text-[0.6875rem] text-muted-foreground">
                        {JSON.stringify({ core: captured.core_patch, scripts: captured.scripts_patch }, null, 2)}
                      </pre>
                    </div>
                  )}
                </div>
              </>
            ) : null}

            <label className="flex flex-col gap-1 text-xs font-medium">
              {t("Recipe name")}
              <Input ref={nameRef} value={draft.name} onChange={(e) => patchDraft({ name: e.target.value })} placeholder={t("Recipe name")} className="h-8" required />
            </label>
            <label className="flex flex-col gap-1 text-xs font-medium">
              {t("Description")}
              <Input value={draft.description} onChange={(e) => patchDraft({ description: e.target.value })} placeholder={t("Description")} className="h-8" />
            </label>
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
              <div className="flex flex-col gap-1 text-xs font-medium">
                <label htmlFor={familyFieldId}>{t("Model family")}</label>
                <SearchSelect
                  id={familyFieldId}
                  options={dialogFamilyOptions}
                  value={draft.modelFamily}
                  onValueChange={(modelFamily) => patchDraft({ modelFamily })}
                />
              </div>
              <label className="flex flex-col gap-1 text-xs font-medium">
                {t("Tags (comma-separated)")}
                <Input value={draft.tagsText} onChange={(e) => patchDraft({ tagsText: e.target.value })} placeholder="turbo, portrait" className="h-8" />
              </label>
            </div>

            <DialogFooter>
              <Button type="button" variant="ghost" size="sm" onClick={() => setDialog(null)}>
                {t("Cancel")}
              </Button>
              <Button type="submit" size="sm" disabled={!draft.name.trim() || save.isPending || (isCapture && !capture?.overrides)}>
                {isCapture ? t("Save recipe") : t("Save")}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <ConfirmDialogView
        open={deleting !== null}
        onOpenChange={(open) => !open && setDeleting(null)}
        title={t("Delete recipe “{{name}}”?", { name: deleting?.name ?? "" })}
        confirmLabel={t("Delete")}
        destructive
        disabled={remove.isPending}
        onConfirm={() => deleting && remove.mutate(deleting.id)}
      />
    </div>
  )
}
