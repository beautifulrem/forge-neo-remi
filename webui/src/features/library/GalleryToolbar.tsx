/** Gallery filter and view-options toolbar. */
import { useQuery } from "@tanstack/react-query"
import { useEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import type { GalleryCategory, GallerySort } from "@/api/types"
import { FadeStrip } from "@/components/FadeStrip"
import { CalendarRange, FilterX, SlidersHorizontal, Star } from "@/components/icons"
import { SearchInput } from "@/components/SearchInput"
import { SearchSelect } from "@/components/SearchSelect"
import { Segmented } from "@/components/Segmented"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { FIELD_BUTTON_CLASS, OptionSelect } from "@/components/ui/select"
import { Toggle } from "@/components/ui/toggle"
import { isComposing } from "@/lib/ime"
import { useDebouncedValue } from "@/lib/use-debounced-value"
import { useFittingPlaceholder } from "@/lib/use-fitting-placeholder"
import { cn } from "@/lib/utils"
import { activeFilters, useGalleryView } from "./filters"
import { CATEGORY_LABELS, daysAgo, SORT_LABELS } from "./labels"
import { galleryFacetsQuery } from "./queries"

const ALL = "__all__"

function SearchBox() {
  const { t } = useTranslation()
  const q = useGalleryView((s) => s.q)
  const set = useGalleryView((s) => s.set)
  const [text, setText] = useState(q)
  const [seen, setSeen] = useState(q)
  if (q !== seen) {
    setSeen(q)
    setText(q)
  }
  const debounced = useDebouncedValue(text, 300)
  useEffect(() => {
    if (debounced !== q) set({ q: debounced })
  }, [debounced, q, set])
  const input = useRef<HTMLInputElement>(null)
  const placeholder = useFittingPlaceholder(input, [t("Search prompts, parameters, file names…"), t("Search…")])
  return (
    <SearchInput
      ref={input}
      value={text}
      onValueChange={setText}
      onKeyDown={(e) => e.key === "Enter" && !isComposing(e) && set({ q: text })}
      placeholder={placeholder}
      aria-label={t("Search the gallery")}
      wrapperClassName="min-w-40 flex-1 @6xl/gallerybar:max-w-80"
      className="text-[0.8rem]"
    />
  )
}

function DateRange() {
  const { t, i18n } = useTranslation()
  const from = useGalleryView((s) => s.from)
  const to = useGalleryView((s) => s.to)
  const set = useGalleryView((s) => s.set)
  const fmt = (d: string) => new Date(`${d}T00:00:00`).toLocaleDateString(i18n.language, { month: "short", day: "numeric" })
  const summary = from && to ? `${fmt(from)} – ${fmt(to)}` : from ? t("Since {{date}}", { date: fmt(from) }) : to ? t("Until {{date}}", { date: fmt(to) }) : t("Any date")
  return (
    <Popover>
      <PopoverTrigger render={<Button variant="ghost" size="sm" className={cn(FIELD_BUTTON_CLASS, "font-normal", (from || to) && "text-primary aria-expanded:text-primary")} />}>
        <span className="sr-only">{t("Date range")}</span>
        <CalendarRange aria-hidden />
        <span title={summary} className="max-w-36 truncate">{summary}</span>
      </PopoverTrigger>
      <PopoverContent aria-label={t("Date range")} align="start" className="w-72">
        <div className="flex flex-col gap-3">
          <div className="grid grid-cols-2 gap-2">
            <label className="flex flex-col gap-1 text-xs font-medium">
              {t("From")}
              <Input type="date" value={from ?? ""} max={to ?? undefined} onChange={(e) => set({ from: e.target.value || null })} className="h-8" />
            </label>
            <label className="flex flex-col gap-1 text-xs font-medium">
              {t("To")}
              <Input type="date" value={to ?? ""} min={from ?? undefined} onChange={(e) => set({ to: e.target.value || null })} className="h-8" />
            </label>
          </div>
          <div className="flex flex-wrap gap-1">
            <Button variant="secondary" size="xs" onClick={() => set({ from: daysAgo(0), to: null })}>{t("Today")}</Button>
            <Button variant="secondary" size="xs" onClick={() => set({ from: daysAgo(6), to: null })}>{t("Last 7 days")}</Button>
            <Button variant="secondary" size="xs" onClick={() => set({ from: daysAgo(29), to: null })}>{t("Last 30 days")}</Button>
            <Button variant="ghost" size="xs" onClick={() => set({ from: null, to: null })} disabled={!from && !to}>{t("Any date")}</Button>
          </div>
        </div>
      </PopoverContent>
    </Popover>
  )
}

function ViewControls({ stacked = false }: { stacked?: boolean }) {
  const { t } = useTranslation()
  const view = useGalleryView()
  const controls = [
    {
      label: t("Sort"),
      control: (
        <OptionSelect
          size="sm"
          aria-label={t("Sort")}
          value={view.sort}
          onValueChange={(sort) => view.set({ sort })}
          options={(Object.keys(SORT_LABELS) as GallerySort[]).map((v) => ({ value: v, label: t(SORT_LABELS[v]) }))}
          className={stacked ? "w-full" : undefined}
        />
      ),
    },
    {
      label: t("Layout"),
      control: (
        <Segmented size="sm" aria-label={t("Layout")} value={view.layout} onValueChange={(layout) => view.set({ layout })} options={[{ value: "justified", label: t("Rows") }, { value: "masonry", label: t("Columns") }]} />
      ),
    },
    {
      label: t("Tile size"),
      control: (
        <Segmented size="sm" aria-label={t("Tile size")} value={view.size} onValueChange={(size) => view.set({ size })} options={[{ value: "s", label: t("S") }, { value: "m", label: t("M") }, { value: "l", label: t("L") }]} />
      ),
    },
  ]
  if (!stacked) return <>{controls.map((c) => <span key={c.label} className="contents">{c.control}</span>)}</>
  return (
    <div className="grid grid-cols-[auto_1fr] items-center gap-x-3 gap-y-2">
      {controls.map((c) => (
        <div key={c.label} className="contents">
          <span className="text-xs text-muted-foreground">{c.label}</span>
          <div className="flex justify-end">{c.control}</div>
        </div>
      ))}
    </div>
  )
}

export function GalleryToolbar() {
  const { t } = useTranslation()
  const view = useGalleryView()
  const facets = useQuery(galleryFacetsQuery)
  const categories = facets.data?.categories ?? []
  const models = facets.data?.models ?? []
  const folders = facets.data?.folders ?? []
  const folderOptions = view.folder && !folders.some((e) => e.name === view.folder) ? [...folders, { name: view.folder, count: 0 }] : folders
  const filtered = activeFilters(view)

  return (
    <div className="@container/gallerybar flex flex-col gap-1.5 border-b border-border/70 bg-background px-3 py-1.5">
      <div className="flex flex-col gap-1.5 @6xl/gallerybar:flex-row @6xl/gallerybar:items-center">
        <div className="flex items-center gap-1.5 @6xl/gallerybar:contents">
          <SearchBox />
          <Popover>
            <PopoverTrigger render={<Button variant="ghost" size="icon-sm" aria-label={t("View options")} title={t("View options")} className="@6xl/gallerybar:hidden" />}>
              <SlidersHorizontal aria-hidden />
            </PopoverTrigger>
            <PopoverContent aria-label={t("View options")} align="end" className="w-auto">
              <ViewControls stacked />
            </PopoverContent>
          </Popover>
        </div>
        <FadeStrip role="group" aria-label={t("Filters")} className="-mx-3 flex items-center gap-1.5 px-3 *:shrink-0 @6xl/gallerybar:mx-0 @6xl/gallerybar:flex-1 @6xl/gallerybar:overflow-visible @6xl/gallerybar:px-0">
          <OptionSelect
            size="sm"
            aria-label={t("Form or folder")}
            value={view.category ?? ALL}
            onValueChange={(v) => view.set({ category: v === ALL ? null : (v as GalleryCategory) })}
            options={[
              { value: ALL, label: t("All images") },
              ...categories.filter((e) => e.count > 0 || e.name === view.category).map((e) => ({ value: e.name, label: `${t(CATEGORY_LABELS[e.name as GalleryCategory] ?? e.name)} · ${e.count}` })),
            ]}
          />
          {folderOptions.length > 0 ? (
            <SearchSelect
              size="sm"
              aria-label={t("Folder")}
              className="w-40"
              value={view.folder ?? ALL}
              onValueChange={(v) => view.set({ folder: v === ALL ? null : v })}
              options={[{ value: ALL, label: t("All folders") }, ...folderOptions.map((f) => ({ value: f.name, label: f.name, hint: String(f.count) }))]}
            />
          ) : null}
          <SearchSelect
            size="sm"
            aria-label={t("Model")}
            className="w-44"
            value={view.model ?? ALL}
            onValueChange={(v) => view.set({ model: v === ALL ? null : v })}
            options={[{ value: ALL, label: t("All models") }, ...models.map((m) => ({ value: m.name, label: m.name, hint: String(m.count) }))]}
          />
          <DateRange />
          <Toggle size="sm" className={FIELD_BUTTON_CLASS} pressed={view.starred} onPressedChange={(starred) => view.set({ starred })} aria-label={t("Starred only")} title={t("Starred only")}>
            <Star className={cn(view.starred && "fill-star text-star")} aria-hidden />
          </Toggle>
          {filtered > 0 ? (
            <Button variant="ghost" size="sm" onClick={view.reset}><FilterX aria-hidden />{t("Clear filters")}</Button>
          ) : null}
          <div className="ml-auto hidden items-center gap-1.5 @6xl/gallerybar:flex">
            <ViewControls />
          </div>
        </FadeStrip>
      </div>
    </div>
  )
}
