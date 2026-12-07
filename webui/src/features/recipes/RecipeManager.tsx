/**
 * Cross-Model Parameter Recipes Manager: dense Linear / Capture One preset
 * matrix without pill clutter — clean typographic hierarchy, inline mono
 * capability/parameter readouts, JSON import/export, and one-click Apply.
 * Lazily loaded.
 */
import { keepPreviousData, useMutation, useQuery } from "@tanstack/react-query"
import { BookOpen, ClipboardPaste, Download, Pencil, Plus, Trash2, Upload } from "@/components/icons"
import { useDeferredValue, useRef, useState } from "react"
import { useRouteParams, useRouteSearch } from "@/app/route-params"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { useLoadFailure } from "@/api/load-failure"
import type { FormTab, Recipe } from "@/api/types"
import { ConfirmDialogView } from "@/components/ConfirmDialogView"
import { LoadFailed, QueryState, SkeletonRows } from "@/components/LoadFailed"
import { SearchInput } from "@/components/SearchInput"
import { Segmented } from "@/components/Segmented"
import { useFilePicker } from "@/components/use-file-picker"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { PRESSED_TINT_CLASS } from "@/components/ui/toggle"
import { errorText } from "@/features/errors/error-text"
import { CATEGORY_LABELS } from "@/features/library/labels"
import { PRESET_LABELS, presetLabel } from "@/features/model-bar/model-options"
import { downloadJson } from "@/lib/download"
import { cn } from "@/lib/utils"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import { recipesQuery, refreshRecipes } from "./api"
import { type CapturedOverrides, captureTabOverrides, countRecipeParams, recipeFileName, recipeHighlights } from "./capture"
import { useApplyRecipe } from "./use-apply-recipe"

const PRIORITY_FAMILIES = ["anima", "qwen21", "flux3", "moss", "fibo"] as const
const FAMILIES = [
  "",
  ...PRIORITY_FAMILIES,
  ...Object.keys(PRESET_LABELS).filter((id) => !(PRIORITY_FAMILIES as readonly string[]).includes(id)),
] as const

type RecipeDraft = { name: string; description: string; modelFamily: string; tagsText: string }
const EMPTY_DRAFT: RecipeDraft = { name: "", description: "", modelFamily: "", tagsText: "" }

const parseTags = (text: string) =>
  text
    .split(",")
    .map((tag) => tag.trim())
    .filter(Boolean)

function RecipeFormFields({
  nameRef,
  draft,
  onPatch,
}: {
  nameRef: React.RefObject<HTMLInputElement | null>
  draft: RecipeDraft
  onPatch: (patch: Partial<RecipeDraft>) => void
}) {
  const { t } = useTranslation()
  return (
    <>
      <label className="flex flex-col gap-1 text-xs font-medium">
        {t("Recipe name")}
        <Input ref={nameRef} value={draft.name} onChange={(event) => onPatch({ name: event.target.value })} placeholder={t("Recipe name")} className="h-8" required />
      </label>
      <label className="flex flex-col gap-1 text-xs font-medium">
        {t("Description")}
        <Input value={draft.description} onChange={(event) => onPatch({ description: event.target.value })} placeholder={t("Description")} className="h-8" />
      </label>
      {/* one column on a phone: side by side the fields cut their placeholders */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <label className="flex flex-col gap-1 text-xs font-medium">
          {t("Model family")}
          <Input value={draft.modelFamily} onChange={(event) => onPatch({ modelFamily: event.target.value })} placeholder="anima / qwen21 / flux3" className="h-8" />
        </label>
        <label className="flex flex-col gap-1 text-xs font-medium">
          {t("Tags (comma-separated)")}
          <Input value={draft.tagsText} onChange={(event) => onPatch({ tagsText: event.target.value })} placeholder="turbo, portrait" className="h-8" />
        </label>
      </div>
    </>
  )
}

/** The filters in the address, beside the queue's (`#/queue?view=recipes&recipes=turbo&family=Qwen`). */
const RECIPE_PARAMS = { recipes: "", family: "" }

export function RecipeManager() {
  const { t, i18n } = useTranslation()
  const [params, setParams] = useRouteParams(RECIPE_PARAMS)
  const [search, setSearch] = useRouteSearch(params.recipes, (recipes) => setParams({ recipes }))
  const family = params.family
  const setFamily = (next: string) => setParams({ family: next })
  // focused through the dialog (`initialFocus`), not `autoFocus`: see the JSON Builder's Load prompt
  const nameRef = useRef<HTMLInputElement>(null)
  const searchRef = useRef<HTMLInputElement>(null)
  const [dialog, setDialog] = useState<{ kind: "capture" } | { kind: "edit"; recipe: Recipe } | null>(null)
  const [captureTab, setCaptureTab] = useState<FormTab>("txt2img")
  const [captureDraft, setCaptureDraft] = useState<RecipeDraft>(EMPTY_DRAFT)
  const [editDraft, setEditDraft] = useState<RecipeDraft>(EMPTY_DRAFT)
  const [deleting, setDeleting] = useState<Recipe | null>(null)

  const isCapture = dialog?.kind === "capture"
  const draft = isCapture ? captureDraft : editDraft
  const patchDraft = (patch: Partial<RecipeDraft>) => {
    const updateDraft = isCapture ? setCaptureDraft : setEditDraft
    updateDraft((prev) => ({ ...prev, ...patch }))
  }

  const q = useDeferredValue(search.trim())
  const filtered = q !== "" || family !== ""
  // the previous list stays while a new search loads, so typing does not flash the skeleton
  const list = useQuery({ ...recipesQuery({ ...(q ? { q } : {}), ...(family ? { model_family: family } : {}) }), placeholderData: keepPreviousData })
  const listFailure = useLoadFailure(list)
  const recipes = list.data?.items ?? []

  // what the capture dialog read from the source form (null while it reads: a form never opened loads its schema first)
  const [capture, setCapture] = useState<{ tab: FormTab; overrides?: CapturedOverrides; error?: unknown; retrying?: boolean } | null>(null)
  const captureRequest = useRef(0)
  /** Reads `tab`; a retry of its failed read keeps the failure up, its Retry busy, until the read ends. */
  const readForm = (tab: FormTab, retry = false) => {
    setCaptureTab(tab)
    setCapture((current) => (retry && current?.error !== undefined && current.tab === tab ? { ...current, retrying: true } : null))
    const request = ++captureRequest.current
    captureTabOverrides(tab).then(
      (overrides) => request === captureRequest.current && setCapture({ tab, overrides }),
      (error: unknown) => request === captureRequest.current && setCapture({ tab, error }),
    )
  }
  const captured = capture?.overrides ?? { core_patch: {}, scripts_patch: {}, count: 0 }

  const save = useMutation({
    mutationFn: () =>
      api.recipes.create({
        name: draft.name.trim(),
        description: draft.description.trim(),
        model_family: draft.modelFamily.trim(),
        tab: captureTab,
        core_patch: captured.core_patch,
        scripts_patch: captured.scripts_patch,
        tags: parseTags(draft.tagsText),
      }),
    onSuccess: () => {
      refreshRecipes()
      setDialog(null)
      setCaptureDraft(EMPTY_DRAFT)
      toast.success(t("Recipe saved"))
    },
    onError: (error) => toast.error(t("Could not save recipe"), { description: errorText(error) }),
  })

  const update = useMutation({
    mutationFn: ({ id, ...body }: { id: string; name: string; description: string; model_family: string | null; tags: string[] }) =>
      api.recipes.update(id, body),
    onSuccess: () => {
      refreshRecipes()
      setDialog(null)
      toast.success(t("Recipe saved"))
    },
    onError: (error) => toast.error(t("Could not save recipe"), { description: errorText(error) }),
  })

  const remove = useMutation({
    mutationFn: (id: string) => api.recipes.delete(id),
    onSuccess: () => {
      refreshRecipes()
      setDeleting(null)
      toast.success(t("Recipe deleted"))
    },
    onError: (error) => toast.error(t("Could not delete recipe"), { description: errorText(error, { 404: t("The recipe was deleted meanwhile.") }) }),
  })

  const apply = useApplyRecipe()

  /** Every recipe, or with a search or family filter on, the recipes it shows (as one recipe's own export). */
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
    let parsed: unknown
    try {
      parsed = JSON.parse(await file.text())
    } catch {
      parsed = null
    }
    if (!parsed || typeof parsed !== "object") {
      toast.error(t("Could not import recipes"), { description: t("This file is not a recipes export.") })
      return
    }
    try {
      const bundle = parsed as { version?: number; recipes?: Partial<Recipe>[] } | Partial<Recipe>[] | Partial<Recipe>
      const listToImport: Partial<Recipe>[] = Array.isArray(bundle)
        ? bundle
        : "recipes" in bundle && Array.isArray(bundle.recipes)
          ? bundle.recipes
          : [bundle as Partial<Recipe>]
      const res = await api.recipes.importRecipes({ version: 1, recipes: listToImport as Record<string, unknown>[], overwrite: true })
      refreshRecipes()
      toast.success(t("Imported {{count}} recipes ({{updated}} updated)", { count: res.added, updated: res.updated }))
    } catch (error) {
      toast.error(t("Could not import recipes"), { description: errorText(error) })
    }
  }

  const importPicker = useFilePicker((file) => void handleImportFile(file), { accept: "application/json,.json" })
  const saving = isCapture ? save.isPending : update.isPending

  return (
    <div className="flex flex-col gap-4">
      {/* the toolbar sits above the panel; the panel's hairline separates them */}
      <div className="flex flex-wrap items-center gap-2">
        <SearchInput
          ref={searchRef}
          value={search}
          onValueChange={setSearch}
          placeholder={t("Search recipes…")}
          aria-label={t("Search recipes…")}
          wrapperClassName="min-w-44 flex-1 sm:max-w-xs"
        />

        <div className="-mx-1 flex flex-wrap items-center gap-0.5 px-1" role="group" aria-label={t("Model family")}>
          {FAMILIES.map((item) => (
            <button
              key={item || "all"}
              type="button"
              aria-pressed={family === item}
              title={item ? presetLabel(item) : undefined}
              onClick={() => setFamily(item)}
              className={cn(
                "h-7 rounded-sm px-2 text-xs font-medium transition-colors outline-none focus-visible:ring-3 focus-visible:ring-focus-ring",
                item && "font-mono",
                "text-muted-foreground hover:bg-muted/50 hover:text-foreground",
                PRESSED_TINT_CLASS,
              )}
            >
              {item ? item : t("All families")}
            </button>
          ))}
        </div>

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

      {/* an inspector panel (`ui/layout/panel.ts`), not a card */}
      <section className={cn("flex flex-col gap-1", panelClass(0))} aria-label={t("Cross-model parameter recipes")}>
        <div className="flex min-h-8 items-center justify-between">
          <h2 className={panelTitleClass(0)}>
            {t("Cross-model parameter recipes")}
            {/* not after a failed load: "0" would say the library is empty */}
            {list.data && !listFailure ? <span className="ml-2 font-mono text-xs font-normal text-muted-foreground tabular-nums">{recipes.length}</span> : null}
          </h2>
        </div>

        <QueryState query={list} loading={<SkeletonRows count={3} className="py-2" />}>
          {() =>
            recipes.length === 0 && filtered ? (
              // a placeholder: a dimmed glyph over one muted line, and the way out
              <div className="flex flex-col items-center gap-2 py-10 text-center">
                <BookOpen className="size-7 text-muted-foreground/45" aria-hidden />
                <p className="text-sm text-muted-foreground">{t("No recipes match")}</p>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => {
                    setSearch("")
                    setParams({ recipes: "", family: "" })
                    // this button leaves with the state: the focus goes to the search, not to the page
                    searchRef.current?.focus()
                  }}
                >
                  {t("Clear filters")}
                </Button>
              </div>
            ) : recipes.length === 0 ? (
              <div className="flex flex-col items-center gap-2 py-10 text-center">
                <BookOpen className="size-7 text-muted-foreground/45" aria-hidden />
                <p className="text-sm font-medium">{t("No recipes yet")}</p>
                <p className="max-w-md text-xs text-balance text-muted-foreground">
                  {t("Capture your current form tweaks as a reusable cross-model recipe, or import one from JSON.")}
                </p>
              </div>
            ) : (
              <ul className="divide-y divide-border/70">
                {recipes.map((recipe) => {
                  const highlights = recipeHighlights(recipe, i18n.language)
                  const paramCount = countRecipeParams(recipe)
                  const metaParts = [recipe.model_family, t(CATEGORY_LABELS[recipe.tab]), t("{{count}} params", { count: paramCount })].filter(Boolean)
                  const detailParts = [...highlights, ...recipe.capabilities, ...recipe.tags.map((tag) => `#${tag}`)]

                  return (
                    <li key={recipe.id} className="flex flex-wrap items-center gap-x-4 gap-y-2 py-3">
                      <div className="min-w-0 flex-1 basis-64">
                        <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-0.5">
                          <span className="truncate text-[0.8rem] font-semibold text-foreground" title={recipe.name}>
                            {recipe.name}
                          </span>
                          <span className="font-mono text-xs text-muted-foreground tabular-nums">{metaParts.join(" · ")}</span>
                        </div>
                        {recipe.description ? (
                          <p className="mt-0.5 truncate text-xs text-muted-foreground" title={recipe.description}>
                            {recipe.description}
                          </p>
                        ) : null}
                        {detailParts.length > 0 ? (
                          <p className="mt-1 truncate font-mono text-[0.6875rem] text-muted-foreground" title={detailParts.join(" · ")}>
                            {detailParts.join(" · ")}
                          </p>
                        ) : null}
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
            onSubmit={(event) => {
              event.preventDefault()
              if (!draft.name.trim() || saving) return
              if (isCapture) {
                if (capture?.overrides) save.mutate()
              } else if (dialog?.kind === "edit") {
                update.mutate({
                  id: dialog.recipe.id,
                  name: draft.name.trim(),
                  description: draft.description.trim(),
                  model_family: draft.modelFamily.trim() || null,
                  tags: parseTags(draft.tagsText),
                })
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
                    onValueChange={(value) => readForm(value)}
                    options={[
                      { value: "txt2img", label: t(CATEGORY_LABELS.txt2img) },
                      { value: "img2img", label: t(CATEGORY_LABELS.img2img) },
                      { value: "extras", label: t(CATEGORY_LABELS.extras) },
                    ]}
                  />
                </div>

                {/* one slot of one height for reading the form, its result and a failure: the dialog does not jump */}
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

            <RecipeFormFields nameRef={nameRef} draft={draft} onPatch={patchDraft} />

            <DialogFooter>
              <Button type="button" variant="ghost" size="sm" onClick={() => setDialog(null)}>
                {t("Cancel")}
              </Button>
              <Button type="submit" size="sm" disabled={!draft.name.trim() || saving || (isCapture && !capture?.overrides)}>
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
