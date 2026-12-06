/** Lazy-loaded body of Generate's Recipes picker popover. */
import { keepPreviousData, useQuery } from "@tanstack/react-query"
import { Loader2, Search } from "@/components/icons"
import { type RefObject, useDeferredValue, useEffect, useState } from "react"
import { useTranslation } from "react-i18next"
import type { FormTab } from "@/api/types"
import { useLoadFailure } from "@/api/load-failure"
import { LoadFailed } from "@/components/LoadFailed"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Skeleton } from "@/components/ui/skeleton"
import { CATEGORY_LABELS } from "@/features/library/labels"
import { cn } from "@/lib/utils"
import { RECIPES_HREF, recipesQuery } from "./api"
import { countRecipeParams } from "./capture"
import type { Recipe } from "./types"
import { useApplyRecipe } from "./use-apply-recipe"

export function RecipePickerList({ tab, onApplied, searchRef }: { tab: FormTab; onApplied: () => void; searchRef: RefObject<HTMLInputElement | null> }) {
  const { t } = useTranslation()
  useEffect(() => {
    searchRef.current?.focus()
  }, [searchRef])
  const [search, setSearch] = useState("")
  const q = useDeferredValue(search.trim())
  const list = useQuery({ ...recipesQuery(q ? { q } : {}), placeholderData: keepPreviousData })
  const failure = useLoadFailure(list)
  const apply = useApplyRecipe(tab)
  const recipes = list.data?.items ?? []
  // this form's recipes first: a recipe captured on the other form applies too, its own params skipped
  const ordered = [...recipes.filter((recipe) => recipe.tab === tab), ...recipes.filter((recipe) => recipe.tab !== tab)]

  const choose = (recipe: Recipe) => apply.mutate(recipe, { onSuccess: onApplied })

  return (
    <div className="flex flex-col gap-2">
      <div className="relative">
        <Search className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden />
        <Input
          ref={searchRef}
          type="search"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          placeholder={t("Search recipes…")}
          aria-label={t("Search recipes…")}
          className="h-7 pl-7 text-xs"
        />
      </div>
      {failure ? (
        <LoadFailed error={failure.error} retrying={failure.retrying} onRetry={() => void list.refetch()} />
      ) : list.isPending ? (
        <div className="flex flex-col gap-1.5" aria-busy="true">
          {Array.from({ length: 3 }, (_, i) => (
            <Skeleton key={i} className="h-9 w-full" />
          ))}
        </div>
      ) : ordered.length === 0 ? (
        <p className="py-4 text-center text-xs text-muted-foreground">{q ? t("No recipes match") : t("No recipes yet")}</p>
      ) : (
        <ul aria-label={t("Recipes")} className="-mx-1 flex max-h-72 flex-col overflow-y-auto overscroll-contain">
          {ordered.map((recipe) => {
            const meta = [recipe.model_family, t(CATEGORY_LABELS[recipe.tab]), t("{{count}} params", { count: countRecipeParams(recipe) })].filter(Boolean)
            const busy = apply.isPending && apply.variables?.id === recipe.id
            return (
              <li key={recipe.id}>
                <button
                  type="button"
                  disabled={apply.isPending}
                  onClick={() => choose(recipe)}
                  title={recipe.description || undefined}
                  className={cn(
                    "flex w-full min-w-0 items-center gap-2 rounded-sm px-2 py-1.5 text-left outline-none",
                    "hover:bg-muted/60 focus-visible:ring-3 focus-visible:ring-focus-ring disabled:opacity-60",
                  )}
                >
                  <span className="flex min-w-0 flex-1 flex-col">
                    <span className="truncate text-[0.8rem] font-medium">{recipe.name}</span>
                    <span className="truncate font-mono text-[0.6875rem] text-muted-foreground tabular-nums">{meta.join(" · ")}</span>
                  </span>
                  {busy ? <Loader2 className="size-3.5 shrink-0 animate-spin text-muted-foreground" aria-hidden /> : null}
                </button>
              </li>
            )
          })}
        </ul>
      )}
      <div className="flex justify-end border-t pt-2">
        <Button variant="ghost" size="xs" render={<a href={RECIPES_HREF} />} nativeButton={false} className="text-muted-foreground">
          {t("Manage recipes")}
        </Button>
      </div>
    </div>
  )
}
