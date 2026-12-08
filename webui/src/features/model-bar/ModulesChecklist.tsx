/** Checkable list of VAE / text-encoder modules backed by `modelsQuery`, preserving selected-but-missing entries. */
import { useQuery } from "@tanstack/react-query"
import { useTranslation } from "react-i18next"
import { useLoadFailure } from "@/api/load-failure"
import { modelsQuery } from "@/api/queries"
import { LoadFailed } from "@/components/LoadFailed"
import { Checkbox } from "@/components/ui/checkbox"
import { cn } from "@/lib/utils"
import { formatBytes } from "./model-options"

export function ModulesChecklist({
  id,
  selected,
  onToggle,
  query = "",
  showSize = false,
  ariaLabelledBy,
  ariaDescribedBy,
  className,
  centerFailure = false,
}: {
  id: string
  selected: readonly string[]
  onToggle: (value: string, checked: boolean) => void
  query?: string
  showSize?: boolean
  ariaLabelledBy: string
  ariaDescribedBy?: string
  className?: string
  centerFailure?: boolean
}) {
  const { t } = useTranslation()
  const models = useQuery(modelsQuery)
  const failure = useLoadFailure(models)
  const loaded = models.data !== undefined
  const modules = (models.data?.modules ?? [...(models.data?.vae ?? []), ...(models.data?.text_encoders ?? [])]).map((m) => ({
    value: m.name,
    label: m.title ?? m.name,
    size: showSize ? formatBytes(m.size) : null,
  }))
  const q = query.trim().toLowerCase()
  const visible = q ? modules.filter((m) => m.label.toLowerCase().includes(q)) : modules
  // Selected files that are no longer listed stay visible so they can be removed; only struck through once loaded.
  const missing = selected.filter((value) => !modules.some((m) => m.value === value))
  const rows = [...missing.map((value) => ({ value, label: value, size: null, missing: loaded })), ...visible.map((m) => ({ ...m, missing: false }))]
  return (
    <div
      role="group"
      aria-labelledby={ariaLabelledBy}
      aria-describedby={ariaDescribedBy}
      className={cn(
        "flex flex-col gap-0.5 overflow-y-auto overscroll-contain",
        // in a short window (a phone held sideways) the list keeps three rows or so and the help
        // below scrolls with the popover; a list of fewer rows than that stays its own height
        showSize && rows.length > 3 && "min-h-24",
        className,
      )}
    >
      {rows.map((m, index) => {
        const checkId = `${id}-${index}` // paths contain spaces and slashes
        return (
          <div key={m.value} className="flex items-center gap-2 rounded-md px-1.5 py-1 hover:bg-accent">
            <Checkbox id={checkId} checked={selected.includes(m.value)} onCheckedChange={(on) => onToggle(m.value, on)} />
            <label htmlFor={checkId} className={cn("min-w-0 flex-1 truncate text-sm", m.missing && "text-muted-foreground line-through")} title={m.label}>
              {m.label}
            </label>
            {m.size ? <span className="shrink-0 text-xs text-muted-foreground tabular-nums">{m.size}</span> : null}
          </div>
        )
      })}
      {failure ? (
        <LoadFailed error={failure.error} retrying={failure.retrying} message={t("Could not load the models")} onRetry={() => void models.refetch()} className={centerFailure ? "justify-center px-2" : "px-2"} />
      ) : models.isPending ? (
        // a first load: the list is not empty yet, it is on its way
        <p role="status" className="px-2 py-3 text-center text-sm text-muted-foreground">{t("Loading…")}</p>
      ) : rows.length === 0 ? (
        <p className="px-2 py-3 text-center text-sm text-muted-foreground">{t("No modules found")}</p>
      ) : null}
    </div>
  )
}
