/** Virtualized settings list with category/section headings and CSS search highlighting. */
import { useVirtualizer } from "@tanstack/react-virtual"
import { SearchX } from "@/components/icons"
import { type Ref, useEffect, useImperativeHandle, useRef } from "react"
import { useTranslation } from "react-i18next"
import { Button } from "@/components/ui/button"
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { cn } from "@/lib/utils"
import { FormProvider, OwnerProvider } from "@/ui/context"
import { useSearchHighlight } from "./highlight"
import { itemKey, sectionOfRow, sectionRowIndex, type SettingsRowItem } from "./settings-model"
import { SETTINGS_FORM, SETTINGS_OWNER, settingsForm } from "./settings-store"
import { SettingItemView } from "./SettingRow"

export type SettingsListHandle = { scrollToSection: (id: string) => void; scrollToTop: () => void }

const estimate = (row: SettingsRowItem | undefined) =>
  !row ? 80 : row.kind === "category" ? 72 : row.kind === "section" ? 44 : row.item.kind === "row" ? 120 : row.item.kind === "separator" ? 20 : 96

function RowView({ row, first }: { row: SettingsRowItem; first: boolean }) {
  const { t } = useTranslation()
  if (row.kind === "category") return <h2 className={cn("pb-1 font-heading text-xl font-semibold tracking-tight", first ? "pt-4" : "pt-10")}>{t(row.label)}</h2>
  if (row.kind === "section") return <h3 id={`settings-section-${row.id}`} className="flex items-baseline gap-2 pt-4 pb-2 text-[0.9375rem] font-semibold text-muted-foreground">{t(row.label)}</h3>
  return <SettingItemView item={row.item} />
}

export function SettingsList({ rows, terms, onSectionInView, onClearFilters, filtering, ref }: {
  rows: SettingsRowItem[]; terms: string[]; onSectionInView: (id: string | null) => void; onClearFilters: () => void; filtering: boolean; ref?: Ref<SettingsListHandle>
}) {
  "use no memo"
  const { t } = useTranslation()
  const scroller = useRef<HTMLDivElement>(null)
  const content = useRef<HTMLDivElement>(null)
  // oxlint-disable-next-line react/incompatible-library
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scroller.current,
    estimateSize: (i) => estimate(rows[i]),
    overscan: 6,
    getItemKey: (i) => { const r = rows[i]; return !r ? i : r.kind === "item" ? `${r.sectionId}/${itemKey(r.item, i)}` : `${r.kind}:${r.id}` },
  })
  useSearchHighlight(content, terms)

  useImperativeHandle(ref, () => ({
    scrollToSection: (id) => { const idx = sectionRowIndex(rows, id); if (idx >= 0) virtualizer.scrollToIndex(idx, { align: "start" }) },
    scrollToTop: () => scroller.current?.scrollTo({ top: 0 }),
  }))

  const inView = rows.length ? sectionOfRow(rows, virtualizer.range?.startIndex ?? 0) : null
  useEffect(() => onSectionInView(inView), [inView, onSectionInView])

  if (!rows.length) {
    return (
      <div className="grid h-full place-items-center p-6">
        <Empty className="max-w-sm">
          <EmptyHeader>
            <EmptyMedia variant="icon"><SearchX aria-hidden /></EmptyMedia>
            <EmptyTitle>{t("No settings found")}</EmptyTitle>
            <EmptyDescription>{t("Try other words, or search for a setting's key.")}</EmptyDescription>
          </EmptyHeader>
          {filtering ? <EmptyContent><Button variant="outline" size="sm" onClick={onClearFilters}>{t("Clear filters")}</Button></EmptyContent> : null}
        </Empty>
      </div>
    )
  }

  return (
    <div ref={scroller} data-settings-scroller className="relative h-full overflow-y-auto overscroll-contain [scrollbar-gutter:stable]" tabIndex={-1}>
      <FormProvider formId={SETTINGS_FORM} store={settingsForm}>
        <OwnerProvider owner={SETTINGS_OWNER}>
          <div ref={content} className="mx-auto w-full max-w-4xl px-4 pb-24 sm:px-6">
            <div className="relative" style={{ height: virtualizer.getTotalSize() }}>
              {virtualizer.getVirtualItems().map((item) => {
                const row = rows[item.index]
                return row ? (
                  <div key={item.key} ref={virtualizer.measureElement} data-index={item.index} className="absolute inset-x-0 top-0" style={{ transform: `translateY(${item.start}px)` }}>
                    <RowView row={row} first={item.index === 0} />
                  </div>
                ) : null
              })}
            </div>
          </div>
        </OwnerProvider>
      </FormProvider>
    </div>
  )
}
