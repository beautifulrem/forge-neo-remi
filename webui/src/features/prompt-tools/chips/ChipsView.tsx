/** Tag-chips prompt view: editable chips with category colours, translations, weights, drag reorder, and tag autocomplete input. */
import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query"
import { Eye, EyeOff, Layers, MessageSquare, Minus, Plus, RotateCcw, Shuffle, Star, Trash2 } from "@/components/icons"
import { type KeyboardEvent, type PointerEvent, useEffect, useId, useMemo, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { Button } from "@/components/ui/button"
import { Combobox, ComboboxChipsInput, ComboboxContent, ComboboxItem, ComboboxList } from "@/components/ui/combobox"
import { Input } from "@/components/ui/input"
import { NumberField } from "@/components/ui/number-field"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { Slider } from "@/components/ui/slider"
import { failureText } from "@/features/errors/error-text"
import type { PromptKind } from "@/features/prompt-editor/facets"
import type { PromptDecoratorProps } from "@/features/prompt-editor/PromptDecorators"
import { isComposing } from "@/lib/ime"
import { useDebouncedValue } from "@/lib/use-debounced-value"
import { cn } from "@/lib/utils"
import { type CompletionItem, type PromptToolsConfig, promptToolsApi, type TagInfo, toolKeys } from "../api"
import { categoryColor, categoryName, compactCount } from "../completion/colors"
import { tagText } from "../completion/insert"
import { translatedKey, translatedTags } from "../translate"
import { appendChips, canToggle, type Chip, displayText, formatChip, moveChip, parsePrompt, type PromptDoc, removeChip, serializePrompt, setChipText, setChipWeight, toggleChip } from "./parse"

export type ChipsViewProps = PromptDecoratorProps & { config: PromptToolsConfig }

const DRAG_THRESHOLD = 5
const WEIGHT_STEP = 0.05
const round2 = (v: number) => Math.round(v * 100) / 100

async function undoInEditor(editor: ChipsViewProps["editor"], redo: boolean) {
  const view = editor()?.view()
  if (!view) return
  const commands = await import("@codemirror/commands")
  ;(redo ? commands.redo : commands.undo)(view)
}

function ChipEditor({ doc, index, info, translation, config, setValue, close }: {
  doc: PromptDoc; index: number; info: TagInfo | undefined; translation: string | undefined; config: PromptToolsConfig; setValue: (value: string) => void; close: () => void
}) {
  const { t, i18n } = useTranslation()
  const client = useQueryClient()
  const textId = useId()
  const chip = doc.chips[index]
  const [text, setText] = useState(chip?.text ?? "")
  const [draft, setDraft] = useState<number | null>(null)
  const pending = useRef<(() => void) | null>(null)
  useEffect(() => () => { pending.current?.() }, [])
  if (!chip) return null

  const weightable = chip.kind === "tag" || chip.kind === "network"
  const editable = chip.kind !== "keyword" && chip.kind !== "comment"
  const weight = round2(chip.weight)
  const shown = draft ?? weight
  const applyWeight = (next: number) => {
    pending.current = null
    setDraft(null)
    const clamped = round2(Math.max(-5, Math.min(5, next)))
    if (clamped !== weight) setValue(setChipWeight(doc, index, clamped))
  }
  const preview = (next: number) => {
    setDraft(next)
    pending.current = () => setValue(setChipWeight(doc, index, round2(Math.max(-5, Math.min(5, next)))))
  }
  const applyText = () => {
    if (text.trim() !== chip.text) {
      pending.current = null
      setValue(setChipText(doc, index, text))
    }
  }
  const category = categoryName(config.tags.source, info?.category, i18n.language)

  const favorite = async () => {
    try {
      await promptToolsApi.favorites.add({ text: formatChip(chip, {}), kind: "tags" })
      await client.invalidateQueries({ queryKey: ["prompt-tools", "favorites"] })
      await client.invalidateQueries({ queryKey: toolKeys.collections })
      toast.success(t("Saved to favorites"))
    } catch (err) {
      toast.error(t("Could not save to favorites"), { description: failureText(err) })
    }
  }

  return (
    <div className="flex flex-col gap-3">
      {editable ? (
        <form className="flex flex-col gap-1" onSubmit={(e) => { e.preventDefault(); applyText(); close() }}>
          <label htmlFor={textId} className="text-xs font-medium text-muted-foreground">{chip.kind === "network" ? t("Name") : t("Tag")}</label>
          <Input id={textId} value={text} onChange={(e) => setText(e.target.value)} onBlur={applyText} className="h-8" spellCheck={false} />
        </form>
      ) : (
        <p className="text-xs break-words whitespace-pre-wrap text-muted-foreground">{chip.text}</p>
      )}
      {category || info?.count || translation ? (
        <p className="flex flex-wrap gap-x-2 text-xs text-muted-foreground">
          {category ? <span>{category}</span> : null}
          {info?.count ? <span>{t("{{count}} posts", { count: compactCount(info.count, i18n.language) })}</span> : null}
          {translation ? <span className="text-foreground">{translation}</span> : null}
        </p>
      ) : null}
      {weightable ? (
        <div className="flex flex-col gap-2">
          <div className="flex items-center gap-1">
            <span className="mr-auto text-xs font-medium text-muted-foreground">{t("Weight")}</span>
            <Button variant="outline" size="icon-xs" aria-label={t("Decrease the weight")} onClick={() => applyWeight(shown - 0.1)}><Minus /></Button>
            <NumberField
              value={shown} step={WEIGHT_STEP} min={-5} max={5} size="sm" steppers={false} className="w-16" inputClassName="text-center" aria-label={t("Weight")}
              onValueChange={(next) => { if (typeof next === "number" && Number.isFinite(next)) preview(next) }}
              onValueCommitted={(next) => { if (typeof next === "number" && Number.isFinite(next)) applyWeight(next) }}
            />
            <Button variant="outline" size="icon-xs" aria-label={t("Increase the weight")} onClick={() => applyWeight(shown + 0.1)}><Plus /></Button>
            <Button variant="ghost" size="icon-xs" aria-label={t("Reset the weight")} disabled={shown === 1} onClick={() => applyWeight(1)}><RotateCcw /></Button>
          </div>
          <Slider
            value={Math.max(0, Math.min(2, shown))} min={0} max={2} step={WEIGHT_STEP} getAriaLabel={() => t("Weight")}
            onValueChange={(next) => { const v = Array.isArray(next) ? next[0] : next; if (typeof v === "number") preview(v) }}
            onValueCommitted={(next) => { const v = Array.isArray(next) ? next[0] : next; if (typeof v === "number") applyWeight(v) }}
          />
        </div>
      ) : null}
      <div className="flex items-center gap-1 border-t pt-2">
        {config.tools.comments && canToggle(chip) ? (
          <Button variant="ghost" size="sm" onClick={() => { pending.current = null; setValue(toggleChip(doc, index)) }}>
            {chip.disabled ? <Eye /> : <EyeOff />}
            {chip.disabled ? t("Enable") : t("Disable")}
          </Button>
        ) : null}
        {editable ? (
          <Button variant="ghost" size="sm" onClick={() => void favorite()}>
            <Star />{t("Favorite")}
          </Button>
        ) : null}
        <Button variant="ghost" size="sm" className="ml-auto text-destructive hover:bg-destructive/10 hover:text-destructive dark:hover:bg-destructive/20" onClick={() => { pending.current = null; close(); setValue(removeChip(doc, index)) }}>
          <Trash2 />{t("Delete")}
        </Button>
      </div>
    </div>
  )
}

function AddTags({ doc, setValue, disabled, empty, config, kind }: {
  doc: PromptDoc; setValue: (value: string) => void; disabled: boolean; empty: boolean; config: PromptToolsConfig; kind: PromptKind
}) {
  const { t, i18n } = useTranslation()
  const [text, setText] = useState("")
  const [open, setOpen] = useState(false)
  const highlighted = useRef<CompletionItem | undefined>(undefined)
  const negative = kind === "negative"
  const completing = config.tags.enabled && (!negative || config.tags.negative)
  const word = useDebouncedValue(text.split(",").at(-1)!.trim(), 150)
  const suggestions = useQuery({
    queryKey: ["prompt-tools", "suggest", word, negative],
    queryFn: ({ signal }) => promptToolsApi.complete({ mode: "tag", q: word, limit: 8, negative }, signal),
    enabled: completing && word.length > 0,
    staleTime: 60_000,
  })
  const items = word && text.trim() ? (suggestions.data ?? []) : []

  const add = (typed: string) => {
    const added = typed.split(",").map((p) => p.trim()).filter(Boolean).join(", ")
    if (!added) return
    setValue(appendChips(doc, added))
    setText("")
  }
  const choose = (item: CompletionItem) => {
    const comma = text.lastIndexOf(",")
    const tag = tagText(item, config.tags)
    add(comma < 0 ? tag : `${text.slice(0, comma + 1)} ${tag}`)
    const name = item.type === "lora" || item.type === "chant" ? (item.label ?? item.text) : item.text
    void promptToolsApi.recordUse({ name, type: item.type, negative }).catch(() => {})
  }

  return (
    <Combobox<CompletionItem>
      items={items} filter={null} value={null} open={open && items.length > 0} onOpenChange={setOpen} inputValue={text}
      onInputValueChange={(next, details) => { if (details.reason === "input-change" || details.reason === "input-clear") { setText(next); setOpen(true) } }}
      onValueChange={(item) => { if (item) choose(item) }}
      onItemHighlighted={(item) => { highlighted.current = item }}
      itemToStringLabel={(item) => item.text}
      disabled={disabled}
    >
      <ComboboxChipsInput
        disabled={disabled} spellCheck={false} aria-label={t("Add tags")} placeholder={empty ? t("Add tags, separated by commas") : t("Add tags")}
        onKeyDown={(e) => {
          if (isComposing(e)) return
          if (e.key === "Enter" && !highlighted.current) {
            e.preventDefault()
            add(text)
          } else if (e.key === "Backspace" && !text && doc.chips.length > 0) {
            e.preventDefault()
            setText(doc.chips.at(-1)!.raw)
            setValue(serializePrompt({ ...doc, chips: doc.chips.slice(0, -1), seps: doc.seps.slice(0, -1), tail: "" }))
          }
        }}
        className="h-6 w-full min-w-0 rounded bg-transparent px-1 text-xs outline-none placeholder:text-muted-foreground focus-visible:ring-3 focus-visible:ring-focus-ring"
      />
      <ComboboxContent className="w-72 min-w-0">
        <ComboboxList>
          {(item: CompletionItem) => {
            const color = item.type === "tag" || item.type === "extra" ? categoryColor(config.tags.source, item.category) : null
            return (
              <ComboboxItem key={`${item.type}:${item.text}`} value={item} className="pr-2 text-xs">
                <span className="min-w-0 flex-1 truncate font-medium" style={color ? { color } : undefined}>
                  {tagText({ ...item, category: null }, { ...config.tags, escape_parentheses: false })}
                </span>
                {item.translation ? <span title={item.translation} className="max-w-28 shrink truncate text-muted-foreground">{item.translation}</span> : null}
                {item.count ? <span className="tabular min-w-9 shrink-0 text-right text-muted-foreground">{compactCount(item.count, i18n.language)}</span> : null}
              </ComboboxItem>
            )
          }}
        </ComboboxList>
      </ComboboxContent>
    </Combobox>
  )
}

function ChipItem({ chip, index, info, translation, config, focused, dragging, dropBefore, disabled, open, onOpenChange, onKeyDown, onPointerDown, onFocus, register, doc, setValue }: {
  chip: Chip; index: number; info: TagInfo | undefined; translation: string | undefined; config: PromptToolsConfig; focused: boolean; dragging: boolean; dropBefore: boolean; disabled: boolean
  open: boolean; onOpenChange: (open: boolean) => void; onKeyDown: (e: KeyboardEvent<HTMLButtonElement>) => void; onPointerDown: (e: PointerEvent<HTMLElement>) => void; onFocus: () => void
  register: (node: HTMLElement | null) => void; doc: PromptDoc; setValue: (value: string) => void
}) {
  const { t } = useTranslation()
  const text = displayText(chip.text)
  const color = chip.kind === "tag" && !chip.disabled ? categoryColor(config.tags.source, info?.category) : null
  const weighted = chip.kind === "network" || Math.abs(chip.weight - 1) > 0.0001
  const weightStr = String(round2(chip.weight))
  const describe = [text, chip.kind === "network" ? t("Extra network") : null, weighted ? t("Weight {{weight}}", { weight: weightStr }) : null, chip.disabled ? t("Disabled") : null, translation ?? null].filter(Boolean).join(", ")

  if (chip.kind === "keyword") {
    return (
      <li ref={register} className={cn("relative flex basis-full items-center gap-2 py-0.5", dropBefore && "before:absolute before:-top-0.5 before:left-0 before:h-0.5 before:w-full before:rounded-full before:bg-primary")}>
        <span aria-hidden className="h-px flex-1 bg-border" />
        <button type="button" tabIndex={focused ? 0 : -1} aria-label={describe} onKeyDown={onKeyDown} onFocus={onFocus} onPointerDown={onPointerDown} disabled={disabled} className="rounded-sm px-1.5 font-mono text-[0.625rem] font-semibold text-muted-foreground outline-none select-none focus-visible:ring-3 focus-visible:ring-focus-ring">
          {chip.text}
        </button>
        <span aria-hidden className="h-px flex-1 bg-border" />
      </li>
    )
  }

  return (
    <li ref={register} className={cn("relative max-w-full", dragging && "opacity-40", dropBefore && "before:absolute before:top-0.5 before:-left-[3px] before:h-[calc(100%-0.25rem)] before:w-0.5 before:rounded-full before:bg-primary")}>
      <Popover open={open} onOpenChange={onOpenChange}>
        <PopoverTrigger
          render={
            <button
              type="button" tabIndex={focused ? 0 : -1} aria-label={describe} onKeyDown={onKeyDown} onFocus={onFocus} onPointerDown={onPointerDown} disabled={disabled}
              className={cn(
                "group/chip flex max-w-full touch-pan-y items-center gap-1 rounded-sm border bg-background px-1.5 py-0.5 text-left text-xs leading-tight transition-colors outline-none select-none",
                "hover:border-foreground/25 focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring data-popup-open:border-primary/60",
                chip.kind === "network" && "border-chart-2/40 bg-chart-2/8",
                chip.kind === "wildcard" && "border-chart-5/40 bg-chart-5/8 italic",
                chip.kind === "comment" && "border-dashed bg-transparent text-muted-foreground italic",
                chip.disabled && "border-dashed bg-muted/40 opacity-70",
              )}
            />
          }
        >
          {chip.kind === "network" ? <Layers aria-hidden className="size-3 shrink-0 text-chart-2" /> : null}
          {chip.kind === "wildcard" ? <Shuffle aria-hidden className="size-3 shrink-0 text-chart-5" /> : null}
          {chip.kind === "comment" ? <MessageSquare aria-hidden className="size-3 shrink-0" /> : null}
          {chip.disabled && chip.kind !== "comment" ? <EyeOff aria-hidden className="size-3 shrink-0 text-muted-foreground" /> : null}
          <span className="flex min-w-0 flex-col py-px">
            <span title={text} className={cn("max-w-64 truncate font-medium", chip.disabled && "line-through decoration-muted-foreground/60")} style={color ? { color } : undefined}>{text}</span>
            {translation ? <span title={translation} className="max-w-64 truncate text-[0.625rem] font-normal text-muted-foreground">{translation}</span> : null}
          </span>
          {weighted ? <span className="tabular shrink-0 rounded-xs bg-primary/10 px-1 text-[0.625rem] font-semibold text-primary">{weightStr}</span> : null}
        </PopoverTrigger>
        <PopoverContent align="start" className="w-72" aria-label={t("Edit “{{tag}}”", { tag: text })}>
          {open ? <ChipEditor doc={doc} index={index} info={info} translation={translation} config={config} setValue={setValue} close={() => onOpenChange(false)} /> : null}
        </PopoverContent>
      </Popover>
    </li>
  )
}

export default function ChipsView({ value, setValue, label, disabled, editor, config, kind }: ChipsViewProps) {
  const { t } = useTranslation()
  const liveId = useId()
  const doc = useMemo(() => parsePrompt(value), [value])
  const [focus, setFocus] = useState(0)
  const [editing, setEditing] = useState<number | null>(null)
  const [drag, setDrag] = useState<{ from: number; drop: number } | null>(null)
  const [announcement, setAnnouncement] = useState("")
  const press = useRef<{ index: number; x: number; y: number; pointer: number } | null>(null)
  const justDragged = useRef(false)
  const nodes = useRef<(HTMLElement | null)[]>([])
  const list = useRef<HTMLUListElement>(null)

  const tags = useMemo(() => [...new Set(doc.chips.filter((c) => c.kind === "tag").map((c) => displayText(c.text)))].sort(), [doc])
  const lookup = useQuery({ queryKey: toolKeys.lookup(tags), queryFn: ({ signal }) => promptToolsApi.lookup(tags, signal), enabled: tags.length > 0, staleTime: Infinity, placeholderData: keepPreviousData })
  const language = config.tools.language
  const translated = useQuery({ queryKey: translatedKey(language), queryFn: () => translatedTags(language), staleTime: Infinity })

  const count = doc.chips.length
  const focusIndex = Math.min(focus, Math.max(count - 1, 0))
  const focusChip = (i: number) => {
    const next = Math.max(0, Math.min(i, count - 1))
    setFocus(next)
    queueMicrotask(() => nodes.current[next]?.querySelector("button")?.focus())
  }
  const move = (from: number, to: number) => {
    if (to < 0 || to >= count || from === to) return
    setValue(moveChip(doc, from, to))
    setAnnouncement(t("Moved “{{tag}}” to position {{position}} of {{count}}", { tag: displayText(doc.chips[from]!.text), position: to + 1, count }))
    focusChip(to)
  }

  const onKeyDown = (index: number) => (e: KeyboardEvent<HTMLButtonElement>) => {
    if ((e.ctrlKey || e.metaKey) && (e.key === "z" || e.key === "Z" || e.key === "y")) {
      e.preventDefault()
      return void undoInEditor(editor, e.key === "y" || e.shiftKey)
    }
    if (e.altKey && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
      e.preventDefault()
      return move(index, index + (e.key === "ArrowLeft" ? -1 : 1))
    }
    const nav: Record<string, number> = { ArrowLeft: index - 1, ArrowUp: index - 1, ArrowRight: index + 1, ArrowDown: index + 1, Home: 0, End: count - 1 }
    if (e.key in nav) {
      e.preventDefault()
      focusChip(nav[e.key]!)
    } else if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault()
      setAnnouncement(t("Removed “{{tag}}”", { tag: displayText(doc.chips[index]!.text) }))
      setValue(removeChip(doc, index))
      focusChip(index >= count - 1 ? index - 1 : index)
    }
  }

  const dropSlot = (x: number, y: number): number => {
    let best = count
    let dist = Infinity
    nodes.current.forEach((node, i) => {
      if (!node) return
      const r = node.getBoundingClientRect()
      const dx = x < r.left ? r.left - x : x > r.right ? x - r.right : 0
      const score = (y >= r.top - 2 && y <= r.bottom + 2 ? 0 : 10_000 + Math.abs(y - (r.top + r.bottom) / 2) * 10) + dx
      if (score < dist) {
        dist = score
        best = x > r.left + r.width / 2 ? i + 1 : i
      }
    })
    return best
  }

  return (
    <div className="flex min-w-0 flex-col gap-1">
      <ul
        ref={list}
        aria-label={t("Tags of {{label}}", { label })}
        onPointerMove={(e) => {
          const start = press.current
          if (!start || start.pointer !== e.pointerId) return
          if (!drag) {
            if (Math.hypot(e.clientX - start.x, e.clientY - start.y) < DRAG_THRESHOLD) return
            list.current?.setPointerCapture(e.pointerId)
          }
          setDrag({ from: start.index, drop: dropSlot(e.clientX, e.clientY) })
        }}
        onPointerUp={(e) => {
          const cur = drag
          press.current = null
          if (!cur) return
          if (list.current?.hasPointerCapture(e.pointerId)) list.current.releasePointerCapture(e.pointerId)
          setDrag(null)
          justDragged.current = true
          setTimeout(() => { justDragged.current = false }, 0)
          move(cur.from, cur.drop > cur.from ? cur.drop - 1 : cur.drop)
        }}
        onPointerCancel={() => { press.current = null; setDrag(null) }}
        className={cn("flex min-h-16 flex-wrap content-start items-start gap-1 rounded-sm border border-transparent bg-field p-1.5 transition-colors", drag && "cursor-grabbing", disabled && "pointer-events-none opacity-60")}
      >
        {(() => {
          const seen = new Map<string, number>()
          return doc.chips.map((chip, index) => {
            const key = displayText(chip.text)
            const base = `${chip.kind}:${chip.text}`
            const occ = seen.get(base) ?? 0
            seen.set(base, occ + 1)
            return (
              <ChipItem
                key={`${base}:${occ}`} chip={chip} index={index} info={chip.kind === "tag" ? lookup.data?.[key] : undefined}
                translation={chip.kind === "tag" ? (lookup.data?.[key]?.translation ?? translated.data?.[key] ?? undefined) : undefined}
                config={config} focused={index === focusIndex} dragging={drag?.from === index}
                dropBefore={drag !== null && drag.drop === index && drag.from !== index && drag.from + 1 !== index}
                disabled={disabled} open={editing === index}
                onOpenChange={(open) => { if (!open || !justDragged.current) setEditing(open ? index : null) }}
                onKeyDown={onKeyDown(index)}
                onPointerDown={(e) => { if (!disabled && e.button === 0) press.current = { index, x: e.clientX, y: e.clientY, pointer: e.pointerId } }}
                onFocus={() => setFocus(index)}
                register={(node) => { nodes.current[index] = node }}
                doc={doc} setValue={setValue}
              />
            )
          })
        })()}
        {drag !== null && drag.drop === count && drag.from !== count - 1 ? <li aria-hidden className="h-6 w-0.5 self-center rounded-full bg-primary" /> : null}
        <li className="min-w-32 flex-1">
          <AddTags doc={doc} setValue={setValue} disabled={disabled} empty={count === 0} config={config} kind={kind} />
        </li>
      </ul>
      <p id={liveId} role="status" aria-live="polite" className="sr-only">{announcement}</p>
    </div>
  )
}
