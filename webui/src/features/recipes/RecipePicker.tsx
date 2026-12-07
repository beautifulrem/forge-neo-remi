/**
 * Generate's Recipes picker (Parameters pane): the saved recipes in a popover, searchable, one click
 * applying a recipe onto the form in view through the same server merge as the Recipes library in
 * Queue (`useApplyRecipe`). Both the list code and data load on the first open; capturing, editing
 * and importing stay in the library, which the popover links to.
 */
import { BookOpen, ChevronDown } from "@/components/icons"
import { Suspense, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import type { FormTab } from "@/api/types"
import { ErrorBoundary } from "@/components/ErrorBoundary"
import { Button } from "@/components/ui/button"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Skeleton } from "@/components/ui/skeleton"
import { retryableLazy } from "@/lib/retryable-lazy"
import { cn } from "@/lib/utils"

const loadRecipePickerList = () => import("./RecipePickerList").then((m) => ({ default: m.RecipePickerList }))
const RecipePickerList = retryableLazy(loadRecipePickerList)

export function RecipePicker({ tab, className }: { tab: FormTab; className?: string }) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  // focused through the popover (`initialFocus`), not `autoFocus` (see the pipeline builder's Save template)
  const searchRef = useRef<HTMLInputElement>(null)
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger
        render={
          <Button
            variant="ghost"
            size="sm"
            className={cn("gap-1.5 text-muted-foreground", className)}
            title={t("Apply a recipe")}
            onPointerEnter={() => void loadRecipePickerList().catch(() => {})}
            onFocus={() => void loadRecipePickerList().catch(() => {})}
          />
        }
      >
        <BookOpen aria-hidden />
        {t("Recipes")}
        <ChevronDown className="size-3.5 opacity-70" aria-hidden />
      </PopoverTrigger>
      <PopoverContent aria-label={t("Apply a recipe")} align="start" className="w-[min(22rem,calc(100vw-2rem))]" initialFocus={searchRef}>
        {/* mounted while open only: code and list load on the first open, not with the form */}
        {open ? (
          <ErrorBoundary inline>
            <Suspense fallback={<Skeleton className="h-28 w-full" />}>
              <RecipePickerList tab={tab} searchRef={searchRef} onApplied={() => setOpen(false)} />
            </Suspense>
          </ErrorBoundary>
        ) : null}
      </PopoverContent>
    </Popover>
  )
}
