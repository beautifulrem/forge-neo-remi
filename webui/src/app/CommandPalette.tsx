/** Ctrl/Cmd+K command palette (lazy chunk). */
import { useEffect, useId, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { SearchIcon } from "@/components/icons"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { InputGroup, InputGroupAddon } from "@/components/ui/input-group"
import { type Command, formatShortcut, useCommands } from "./commands"

type IndexedCommand = { command: Command; label: string; score: number; index: number }

function matchScore(label: string, command: Command, needle: string, terms: string[]): number {
  if (!needle) return 1
  const lowerLabel = label.toLowerCase()
  const haystack = [lowerLabel, command.label.toLowerCase(), command.id.toLowerCase(), ...(command.keywords ?? []).map((k) => k.toLowerCase())].join(" ")
  for (const term of terms) {
    if (!haystack.includes(term)) return 0
  }
  if (lowerLabel === needle) return 4
  if (lowerLabel.startsWith(needle)) return 3
  if (lowerLabel.includes(needle)) return 2
  return 1
}

function filterAndGroup(commands: Command[], query: string, t: (key: string) => string): { groups: [string, IndexedCommand[]][]; flat: IndexedCommand[] } {
  const needle = query.trim().toLowerCase()
  const terms = needle ? needle.split(/\s+/) : []
  const raw = new Map<string, Omit<IndexedCommand, "index">[]>()
  for (const command of commands) {
    const label = t(command.label)
    const score = matchScore(label, command, needle, terms)
    if (score === 0) continue
    const list = raw.get(command.group)
    if (list) list.push({ command, label, score })
    else raw.set(command.group, [{ command, label, score }])
  }
  let entries = [...raw]
  if (needle) {
    for (const [, list] of entries) list.sort((a, b) => b.score - a.score)
    entries = entries.sort(([, a], [, b]) => (b[0]?.score ?? 0) - (a[0]?.score ?? 0))
  }
  const flat: IndexedCommand[] = []
  const groups: [string, IndexedCommand[]][] = entries.map(([group, list]) => [
    group,
    list.map((entry) => {
      const item: IndexedCommand = { ...entry, index: flat.length }
      flat.push(item)
      return item
    }),
  ])
  return { groups, flat }
}

function CommandPaletteBody({ onClose }: { onClose: () => void }) {
  const { t } = useTranslation()
  const sources = useCommands((s) => s.sources)
  const [query, setQuery] = useState("")
  const [activeIndex, setActiveIndex] = useState(0)
  const listId = useId()
  const inputRef = useRef<HTMLInputElement>(null)
  const itemRefs = useRef<(HTMLDivElement | null)[]>([])

  const allCommands = useMemo(() => Object.values(sources).flat(), [sources])
  const { groups, flat } = useMemo(() => filterAndGroup(allCommands, query, t), [allCommands, query, t])
  const clampedIndex = flat.length === 0 ? -1 : Math.min(activeIndex, flat.length - 1)

  useEffect(() => {
    const raf = requestAnimationFrame(() => inputRef.current?.focus())
    return () => cancelAnimationFrame(raf)
  }, [])

  const scrollOptionIntoView = (index: number) => {
    itemRefs.current[index]?.scrollIntoView?.({ block: "nearest" })
  }

  const run = (command: Command) => {
    onClose()
    // Let the dialog close (and restore focus) before the command moves focus.
    requestAnimationFrame(() => command.run())
  }

  const handleKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    const count = flat.length
    if (count === 0) return
    if (event.key === "ArrowDown") {
      event.preventDefault()
      const next = (clampedIndex + 1) % count
      setActiveIndex(next)
      scrollOptionIntoView(next)
    } else if (event.key === "ArrowUp") {
      event.preventDefault()
      const next = (clampedIndex - 1 + count) % count
      setActiveIndex(next)
      scrollOptionIntoView(next)
    } else if (event.key === "Home") {
      event.preventDefault()
      setActiveIndex(0)
      scrollOptionIntoView(0)
    } else if (event.key === "End") {
      event.preventDefault()
      setActiveIndex(count - 1)
      scrollOptionIntoView(count - 1)
    } else if (event.key === "Enter") {
      const selected = flat[clampedIndex]
      if (selected) {
        event.preventDefault()
        run(selected.command)
      }
    }
  }

  const activeId = clampedIndex >= 0 ? `${listId}-opt-${clampedIndex}` : undefined

  return (
    <div data-slot="command" className="flex min-h-0 size-full flex-col overflow-hidden rounded-xl! bg-popover p-1 text-popover-foreground">
      <div data-slot="command-input-wrapper" className="p-1 pb-0">
        <InputGroup className="h-8! rounded-md! border-transparent bg-field shadow-none! *:data-[slot=input-group-addon]:pl-2!">
          <input
            ref={inputRef}
            autoFocus
            type="text"
            role="combobox"
            aria-expanded={true}
            aria-controls={listId}
            aria-autocomplete="list"
            aria-activedescendant={activeId}
            aria-label={t("Search for a page or an action")}
            data-slot="command-input"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value)
              setActiveIndex(0)
            }}
            onKeyDown={handleKeyDown}
            placeholder={t("Type a command or search…")}
            className="w-full bg-transparent text-sm outline-none placeholder:text-muted-foreground disabled:cursor-not-allowed disabled:opacity-50"
          />
          <InputGroupAddon>
            <SearchIcon className="size-4 shrink-0 opacity-50" />
          </InputGroupAddon>
        </InputGroup>
      </div>

      <div
        id={listId}
        role="listbox"
        aria-label={t("Search for a page or an action")}
        data-slot="command-list"
        className="no-scrollbar min-h-0 max-h-[min(60vh,26rem)] flex-1 scroll-py-1 overflow-x-hidden overflow-y-auto outline-none"
      >
        {groups.map(([group, items], groupIdx) => {
          const headingId = `${listId}-grp-${groupIdx}`
          return (
            <div key={group} role="group" aria-labelledby={headingId} data-slot="command-group" className="overflow-hidden p-1 text-foreground">
              <div id={headingId} role="presentation" className="px-2 py-1.5 text-xs font-medium text-muted-foreground">
                {t(group)}
              </div>
              {items.map(({ command, label, index }) => {
                const selected = index === clampedIndex
                const Icon = command.icon
                return (
                  <div
                    key={command.id}
                    id={`${listId}-opt-${index}`}
                    ref={(el) => {
                      itemRefs.current[index] = el
                    }}
                    role="option"
                    aria-selected={selected}
                    data-slot="command-item"
                    data-selected={selected ? "true" : undefined}
                    onMouseMove={() => {
                      if (activeIndex !== index) setActiveIndex(index)
                    }}
                    onClick={() => run(command)}
                    className="group/command-item relative flex cursor-default items-center gap-2 rounded-md px-2 py-1.5 text-sm outline-none select-none data-selected:bg-muted data-selected:text-foreground [&_svg]:pointer-events-none [&_svg]:shrink-0 [&_svg:not([class*='size-'])]:size-4 data-selected:*:[svg]:text-foreground"
                  >
                    {Icon ? <Icon aria-hidden /> : null}
                    <span title={label} className="truncate">{label}</span>
                    {command.shortcut ? (
                      <span
                        data-slot="command-shortcut"
                        className="ml-auto text-xs tracking-widest text-muted-foreground group-data-selected/command-item:text-foreground touch-only:hidden"
                      >
                        {formatShortcut(command.shortcut)}
                      </span>
                    ) : null}
                  </div>
                )
              })}
            </div>
          )
        })}
      </div>
      {flat.length === 0 ? (
        <div role="status" data-slot="command-empty" className="py-6 text-center text-sm">
          {t("No results.")}
        </div>
      ) : null}
    </div>
  )
}

export default function CommandPalette() {
  const { t } = useTranslation()
  const open = useCommands((s) => s.palette)
  const setOpen = useCommands((s) => s.setPalette)

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogHeader className="sr-only">
        <DialogTitle>{t("Command palette")}</DialogTitle>
        <DialogDescription>{t("Search for a page or an action")}</DialogDescription>
      </DialogHeader>
      {/* opens a third of the way down: no taller than the room below that (less 1rem and the home
          indicator), its list shrinking in a short window (a phone held sideways) */}
      <DialogContent
        className="top-1/3 flex max-h-[calc(200%/3_-_1rem_-_env(safe-area-inset-bottom))] translate-y-0 flex-col overflow-hidden rounded-xl! p-0 sm:max-w-lg"
        showCloseButton={false}
      >
        {open ? <CommandPaletteBody onClose={() => setOpen(false)} /> : null}
      </DialogContent>
    </Dialog>
  )
}
