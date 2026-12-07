/** Quick tag groups popover: toggle categorized tags in/out of the prompt. */
import { useQuery } from "@tanstack/react-query"
import { useDeferredValue, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { QueryState } from "@/components/LoadFailed"
import { Empty, EmptyDescription, EmptyHeader, EmptyTitle } from "@/components/ui/empty"
import { Spinner } from "@/components/ui/spinner"
import { PRESSED_TINT_CLASS } from "@/components/ui/toggle"
import { toServerLocale, useLocale } from "@/i18n"
import { useScrollFade } from "@/lib/use-scroll-fade"
import { cn } from "@/lib/utils"
import { promptToolsApi, type TagCategory, toolKeys } from "../api"
import { findTag, parsePrompt, tagKey, toggleTag } from "../chips/parse"
import { groupTagText, type PanelProps } from "./helpers"
import { PanelHeader, SearchBox } from "./panel"

type FlatTag = { tag: string; label: string | null; group: string }

function TagButton({ item, pressed, disabled, onToggle }: { item: FlatTag; pressed: boolean; disabled: boolean; onToggle: () => void }) {
  const { t } = useTranslation()
  const shown = item.label && item.label !== item.tag ? item.label : null
  return (
    <button
      type="button" aria-pressed={pressed} disabled={disabled}
      title={pressed ? t("Remove “{{tag}}” from the prompt", { tag: item.tag }) : t("Add “{{tag}}” to the prompt", { tag: item.tag })}
      onClick={onToggle}
      className={cn(
        "flex max-w-full min-w-0 flex-col items-start rounded-md border px-2 py-1 text-left text-xs leading-tight transition-colors outline-none",
        "hover:bg-muted focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring disabled:opacity-50",
        "border-border bg-background aria-pressed:border-primary/50",
        PRESSED_TINT_CLASS,
      )}
    >
      <span className="max-w-full truncate font-medium">{shown ?? item.tag}</span>
      {shown ? <span title={item.tag} className="max-w-full truncate text-[0.625rem] text-muted-foreground">{item.tag}</span> : null}
    </button>
  )
}

export default function GroupsPanel({ value, setValue, disabled, config }: PanelProps) {
  const { t } = useTranslation()
  const locale = toServerLocale(useLocale((s) => s.locale))
  const groups = useQuery({ queryKey: toolKeys.groups(locale), queryFn: ({ signal }) => promptToolsApi.groups(locale, signal), staleTime: Infinity })
  const [category, setCategory] = useState(0)
  const [query, setQuery] = useState("")
  const search = useDeferredValue(query.trim())
  const doc = useMemo(() => parsePrompt(value), [value])
  const categories: TagCategory[] = useMemo(() => groups.data ?? [], [groups.data])
  const current = categories[Math.min(category, Math.max(categories.length - 1, 0))]

  const found = useMemo(() => {
    if (!search) return null
    const q = search.toLowerCase()
    const qk = tagKey(q)
    const out: FlatTag[] = []
    for (const cat of categories) for (const g of cat.groups) for (const tag of g.tags) {
      if (tag.tag.toLowerCase().includes(q) || tagKey(tag.tag).includes(qk) || (tag.label?.toLowerCase().includes(q) ?? false)) {
        out.push({ tag: tag.tag, label: tag.label ?? null, group: `${cat.name} · ${g.name}` })
        if (out.length >= 200) return out
      }
    }
    return out
  }, [categories, search])

  const toggle = (tag: string) => setValue(toggleTag(value, groupTagText(tag, config.tags)))
  const isIn = (tag: string) => findTag(doc, tag) >= 0

  return (
    <div className="flex max-h-[inherit] min-h-0 flex-col">
      <PanelHeader title={t("Quick tags")}>
        <SearchBox value={query} onChange={setQuery} placeholder={t("Search tags")} className="w-44" />
      </PanelHeader>
      <QueryState query={groups} className="justify-center px-3" loading={<div className="flex h-40 items-center justify-center"><Spinner aria-label={t("Loading")} /></div>}>
        {() =>
          !categories.length ? (
            <Empty className="py-8">
              <EmptyHeader>
                <EmptyTitle>{t("No tag groups")}</EmptyTitle>
                <EmptyDescription>{t("Add YAML files to the group_tags folder of the prompt tools extension.")}</EmptyDescription>
              </EmptyHeader>
            </Empty>
          ) : found ? (
            <div className="min-h-0 flex-1 overflow-y-auto p-3">
              {!found.length ? (
                <p className="py-6 text-center text-sm text-muted-foreground">{t("No tags match “{{query}}”", { query: search })}</p>
              ) : (
                <ul className="flex flex-wrap gap-1.5" aria-label={t("Search results")}>
                  {found.map((item) => (
                    <li key={`${item.group}:${item.tag}`} className="max-w-full" title={item.group}>
                      <TagButton item={item} pressed={isIn(item.tag)} disabled={disabled} onToggle={() => toggle(item.tag)} />
                    </li>
                  ))}
                </ul>
              )}
            </div>
          ) : (
            <>
              <CategoryStrip categories={categories} current={current} onSelect={setCategory} />
              <div role="tabpanel" aria-label={current?.name} className="min-h-0 flex-1 space-y-3 overflow-y-auto p-3">
                {current?.groups.map((group) => (
                  <section key={group.name} aria-label={group.name} className="space-y-1.5">
                    <h3 className="flex items-center gap-1.5 text-xs font-semibold text-muted-foreground">
                      <span aria-hidden className="size-2 rounded-full bg-muted-foreground/40" style={group.color ? { background: group.color } : undefined} />
                      {group.name}
                    </h3>
                    <ul className="flex flex-wrap gap-1.5">
                      {group.tags.map((tag) => (
                        <li key={tag.tag} className="max-w-full">
                          <TagButton item={{ tag: tag.tag, label: tag.label ?? null, group: group.name }} pressed={isIn(tag.tag)} disabled={disabled} onToggle={() => toggle(tag.tag)} />
                        </li>
                      ))}
                    </ul>
                  </section>
                ))}
              </div>
            </>
          )
        }
      </QueryState>
    </div>
  )
}

function CategoryStrip({ categories, current, onSelect }: { categories: readonly TagCategory[]; current: TagCategory | undefined; onSelect: (index: number) => void }) {
  const { t } = useTranslation()
  const strip = useRef<HTMLDivElement>(null)
  const fade = useScrollFade(strip, current?.name)
  return (
    <div
      ref={strip} style={fade} role="tablist" aria-label={t("Tag categories")}
      className="flex shrink-0 gap-1 overflow-x-auto border-b px-2 py-1.5 [scrollbar-width:none]"
      onKeyDown={(e) => {
        const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0
        if (!step && e.key !== "Home" && e.key !== "End") return
        e.preventDefault()
        const next = e.key === "Home" ? 0 : e.key === "End" ? categories.length - 1 : (categories.indexOf(current!) + step + categories.length) % categories.length
        onSelect(next)
        e.currentTarget.querySelectorAll<HTMLButtonElement>("[role=tab]")[next]?.focus()
      }}
    >
      {categories.map((cat, i) => (
        <button
          key={cat.name} type="button" role="tab" aria-selected={cat === current} data-active={cat === current || undefined} tabIndex={cat === current ? 0 : -1}
          onClick={() => onSelect(i)}
          className={cn(
            "shrink-0 rounded-md px-2 py-1 text-xs font-medium whitespace-nowrap transition-colors outline-none focus-visible:ring-3 focus-visible:ring-focus-ring",
            cat === current ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:bg-muted hover:text-foreground",
          )}
        >
          {cat.name}
        </button>
      ))}
    </div>
  )
}
