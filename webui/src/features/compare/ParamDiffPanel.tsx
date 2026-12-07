/** Collapsible structured Parameters Diff panel for `CompareDialog` (lazy chunk). */
import { useQuery } from "@tanstack/react-query"
import { ArrowRightLeft, ChevronDown, ClipboardPaste, Loader2 } from "@/components/icons"
import { Fragment, type ReactNode, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import type { FormTab } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { PRESSED_TINT_CLASS } from "@/components/ui/toggle"
import { errorText } from "@/features/errors/error-text"
import { infotextKeyLabel } from "@/features/infotext/display"
import { cn } from "@/lib/utils"
import { getFormStore } from "@/ui/form-store"
import { lockNote } from "@/ui/locks"
import { applyCompareDiffToForm, fetchCompareDiff, type TokenDiff, totalDiffCount } from "./param-diff"

export type CompareSide = { id: string; name: string; infotext?: string | null; tab?: string | null }

const hasVal = (v: unknown) => v !== null && v !== undefined && v !== ""
const nameBreaks = (v: unknown): ReactNode =>
  String(v).split(/(?<=[._/\\])/).filter(Boolean).map((p, i) => <Fragment key={i}>{i > 0 ? <wbr /> : null}{p}</Fragment>)

function TokenDiffRow({ title, diff }: { title: string; diff: TokenDiff }) {
  const { t } = useTranslation()
  const changed = diff.added.length > 0 || diff.removed.length > 0
  return (
    <div className="flex flex-col gap-1.5 border-t border-border/60 pt-2">
      <div className="flex items-center gap-2 text-xs font-medium text-foreground">
        <span>{title}</span>
        {changed ? (
          <span className="flex items-center gap-1.5 font-mono text-[0.6875rem] tabular-nums">
            {diff.removed.length ? <span className="text-diff-del">−{diff.removed.length}</span> : null}
            {diff.added.length ? <span className="text-diff-add">+{diff.added.length}</span> : null}
          </span>
        ) : <span className="font-mono text-[0.6875rem] font-normal text-muted-foreground">{t("Unchanged")}</span>}
      </div>
      {changed ? (
        <div className="flex flex-wrap gap-1 font-mono text-[0.6875rem] leading-relaxed">
          {diff.removed.map((tok, i) => <span key={`r-${i}-${tok}`} className="rounded-xs bg-diff-del-bg px-1.5 py-0.5 text-diff-del line-through decoration-current/55" title={`${t("Removed")} (A)`}>− {tok}</span>)}
          {diff.added.map((tok, i) => <span key={`a-${i}-${tok}`} className="rounded-xs bg-diff-add-bg px-1.5 py-0.5 text-diff-add" title={`${t("Added")} (B)`}>+ {tok}</span>)}
          {diff.unchanged.map((tok, i) => <span key={`u-${i}-${tok}`} className="px-1 py-0.5 text-muted-foreground">{tok}</span>)}
        </div>
      ) : diff.a ? <p title={diff.a} className="line-clamp-2 font-mono text-xs text-muted-foreground">{diff.a}</p> : null}
    </div>
  )
}

type DiffTableRow = { id: string; label: ReactNode; labelTitle?: string; a: unknown; b: unknown; changed?: boolean }

function DiffTableSection({ title, rows, headerLabel, fixed, labelClassName, wrapValues = true, muteEmpty = false }: {
  title: string; rows: DiffTableRow[]; headerLabel?: string; fixed?: boolean; labelClassName: string; wrapValues?: boolean; muteEmpty?: boolean
}) {
  if (!rows.length) return null
  const valCls = cn(fixed && "w-1/3", "px-2.5 py-1", wrapValues && "[overflow-wrap:anywhere]")
  const fmt = (v: unknown) => (wrapValues ? nameBreaks(v) : String(v))
  return (
    <div className="flex flex-col gap-1.5 border-t border-border/60 pt-2">
      <h4 className="text-xs font-medium text-foreground">{title}</h4>
      <div className="overflow-x-auto rounded-md bg-background">
        <table className={cn("w-full border-collapse text-xs", fixed && "table-fixed font-mono tabular-nums")}>
          {headerLabel ? (
            <thead>
              <tr className="border-b border-border/70 bg-muted/35 text-left text-[0.6875rem] text-muted-foreground">
                <th className="w-1/3 px-2.5 py-1 font-medium">{headerLabel}</th>
                <th className="w-1/3 px-2.5 py-1 font-mono font-medium">A</th>
                <th className="w-1/3 px-2.5 py-1 font-mono font-medium">B</th>
              </tr>
            </thead>
          ) : null}
          <tbody className={cn("divide-y divide-border/50", !fixed && "font-mono tabular-nums")}>
            {rows.map((row) => {
              const hasA = hasVal(row.a)
              const hasB = hasVal(row.b)
              const hi = row.changed ?? true
              return (
                <tr key={row.id}>
                  <td className={cn(fixed && "w-1/3", "px-2.5 py-1 font-sans", labelClassName)} title={row.labelTitle}>{row.label}</td>
                  <td className={cn(valCls, hi && hasA ? "bg-diff-del-bg/60 text-diff-del" : muteEmpty && !hasA && "text-muted-foreground")}>{hasA ? fmt(row.a) : "—"}</td>
                  <td className={cn(valCls, hi && hasB ? "bg-diff-add-bg/60 font-medium text-diff-add" : muteEmpty && !hasB && "text-muted-foreground")}>{hasB ? fmt(row.b) : "—"}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export function ParamDiffPanel({ a, b, onApplied }: { a: CompareSide; b: CompareSide; onApplied?: () => void }) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(true)
  const [onlyDiffs, setOnlyDiffs] = useState(true)
  const [applying, setApplying] = useState<"a" | "b" | null>(null)
  const query = useQuery({ queryKey: ["compare", "diff", a.id, b.id, a.infotext ?? "", b.infotext ?? ""], queryFn: ({ signal }) => fetchCompareDiff(a, b, signal), staleTime: 60_000 })
  const diff = query.data
  const count = diff ? totalDiffCount(diff) : 0
  const hasMetadata = Boolean((diff?.infotext_a ?? a.infotext) || (diff?.infotext_b ?? b.infotext))
  const targetTab: FormTab = b.tab === "img2img" || a.tab === "img2img" ? "img2img" : "txt2img"

  const applySide = async (side: "a" | "b") => {
    if (!diff) return
    setApplying(side)
    try {
      const { count: applied, locked } = await applyCompareDiffToForm(diff, side, targetTab)
      const note = lockNote(getFormStore(targetTab).getState().index, locked)
      if (!applied && !note) toast.info(t("No parameter differences to apply"))
      else {
        toast.success(side === "a" ? t("Applied A differences ({{count}})", { count: applied }) : t("Applied B differences ({{count}})", { count: applied }), note ? { description: note } : undefined)
        if (applied > 0) onApplied?.()
      }
    } catch (err) { toast.error(t("Could not apply parameter differences"), { description: errorText(err) }) } finally { setApplying(null) }
  }

  const coreRows = diff ? (onlyDiffs ? diff.core_diffs.map((r) => ({ key: r.key, a: r.a, b: r.b, changed: true })) : (diff.all_core ?? diff.core_diffs.map((r) => ({ key: r.key, a: r.a, b: r.b, changed: true })))) : []

  return (
    <Collapsible open={open} onOpenChange={setOpen} className="border-t border-border pt-2">
      <div className="@container/diffbar flex flex-wrap items-center gap-2">
        <CollapsibleTrigger className="flex h-7 items-center gap-1.5 rounded-sm px-1 text-xs font-semibold text-foreground outline-none focus-visible:ring-3 focus-visible:ring-focus-ring">
          <ChevronDown className={cn("size-3.5 text-muted-foreground transition-transform duration-150", !open && "-rotate-90")} aria-hidden />
          <ArrowRightLeft className="size-3.5 text-muted-foreground" aria-hidden />
          <span>{t("Parameters diff")}</span>
          {query.isPending ? <Loader2 className="size-3.5 animate-spin text-muted-foreground" aria-hidden /> : hasMetadata ? (
            <>
              <span className="text-muted-foreground/50 select-none" aria-hidden>·</span>
              <span className="font-mono text-[0.6875rem] font-normal text-muted-foreground tabular-nums">{count === 0 ? t("Identical parameters") : t("{{count}} differences", { count })}</span>
            </>
          ) : null}
        </CollapsibleTrigger>
        {open && diff && hasMetadata ? (
          <div className="ml-auto flex items-center gap-1.5 @max-[24rem]/diffbar:grid @max-[24rem]/diffbar:w-full @max-[24rem]/diffbar:grid-cols-2">
            <Button variant="ghost" size="sm" className={cn("h-7 px-2 text-xs text-muted-foreground hover:text-foreground @max-[24rem]/diffbar:col-span-2 @max-[24rem]/diffbar:justify-self-start", PRESSED_TINT_CLASS)} aria-pressed={onlyDiffs} onClick={() => setOnlyDiffs((v) => !v)}>
              {t("Only differences")}
            </Button>
            {count > 0 ? (["a", "b"] as const).map((side) => (
              <Button key={side} variant="outline" size="sm" className="h-7 gap-1 px-2 text-xs" disabled={applying !== null} onClick={() => void applySide(side)}>
                <ClipboardPaste className="size-3" aria-hidden />{side === "a" ? t("Apply A to form") : t("Apply B to form")}
              </Button>
            )) : null}
          </div>
        ) : null}
      </div>

      <CollapsibleContent>
        <div role="region" aria-label={t("Parameters diff")} tabIndex={0} className="-mx-1 mt-2 max-h-60 overflow-y-auto rounded-sm px-1 outline-none focus-visible:ring-3 focus-visible:ring-focus-ring">
          {!hasMetadata ? (
            <p className="py-3 text-xs text-muted-foreground">{t("No parameter metadata available for either image.")}</p>
          ) : diff ? (
            <div className="flex flex-col gap-2.5 pb-1">
              {!onlyDiffs || diff.prompt_diff.added.length || diff.prompt_diff.removed.length ? <TokenDiffRow title={t("Prompt diff")} diff={diff.prompt_diff} /> : null}
              {(!onlyDiffs || diff.negative_diff.added.length || diff.negative_diff.removed.length) && (diff.negative_diff.a || diff.negative_diff.b) ? <TokenDiffRow title={t("Negative prompt diff")} diff={diff.negative_diff} /> : null}
              <DiffTableSection
                title={t("Core parameters")} headerLabel={t("Parameter")} labelClassName="font-medium text-muted-foreground"
                rows={coreRows.map((r) => { const label = infotextKeyLabel(t, r.key); return { id: r.key, label, labelTitle: label === r.key ? undefined : r.key, a: r.a, b: r.b, changed: r.changed } })}
              />
              <DiffTableSection title={t("LoRAs")} fixed wrapValues={false} muteEmpty labelClassName="truncate font-medium text-foreground" rows={diff.lora_diffs.map((l) => ({ id: l.name, label: l.name, labelTitle: l.name, a: l.a, b: l.b }))} />
              <DiffTableSection
                title={t("Active extensions")} fixed muteEmpty labelClassName="text-muted-foreground [overflow-wrap:anywhere]"
                rows={diff.extension_diffs.map((e) => ({ id: `${e.group}:${e.key}`, label: <><span className="font-mono text-[0.6875rem] text-foreground">{e.group}</span><span className="mx-1 text-muted-foreground/50" aria-hidden>/</span>{e.key}</>, a: e.a, b: e.b }))}
              />
              {count === 0 && onlyDiffs ? <p className="py-2 text-xs text-muted-foreground">{t("Identical parameters")}</p> : null}
            </div>
          ) : null}
        </div>
      </CollapsibleContent>
    </Collapsible>
  )
}
