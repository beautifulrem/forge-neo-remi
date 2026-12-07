/** Inspector sections (resolution, save/load, VGL studio controls, items list) for JSON Builder. */
import { Braces, Expand, FileDown, FileInput, FileUp, Pencil, Plus, Ratio, Trash2, X } from "@/components/icons"
import { type ReactNode, useId, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import type { FormTab } from "@/api/types"
import { Segmented } from "@/components/Segmented"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { NumberField } from "@/components/ui/number-field"
import { OptionSelect } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { useFilePicker } from "@/components/use-file-picker"
import { downloadJson } from "@/lib/download"
import { cn } from "@/lib/utils"
import { errorTextId } from "@/ui/a11y"
import { FieldError } from "@/ui/Field"
import { getFormStore } from "@/ui/form-store"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import {
  ASPECT_RATIOS,
  type AspectRatio,
  type Box,
  buildDraft,
  decompileFlux3Prompt,
  decompilePrompt,
  decompileVglPrompt,
  draftErrorText,
  type EditableField,
  isFlux3Prompt,
  isVglPrompt,
  type Item,
  itemColor,
  type Label,
  LABEL_NAMES,
  LABELS,
  type Missing,
  missingMessageId,
  resolutionFor,
  round16,
  splitPrompt,
  VGL_LICENSE,
  VGL_STYLE_MEDIUMS,
  type VglFields,
} from "./model"
import { useBuilder } from "./store"

const TARGET_NAMES: Record<Extract<FormTab, "txt2img" | "img2img">, string> = { txt2img: "txt2img", img2img: "img2img" }
const CORNERS = ["x1", "y1", "x2", "y2"] as const
const VGL_INPUTS: readonly { key: keyof VglFields; suffix: string; label: string; span?: boolean }[] = [
  { key: "lightingConditions", suffix: "light", label: "Lighting" },
  { key: "backgroundSetting", suffix: "bg", label: "Background setting", span: true },
  { key: "moodAtmosphere", suffix: "mood", label: "Mood and atmosphere" },
  { key: "cameraAngle", suffix: "angle", label: "Camera angle" },
  { key: "lensFocalLength", suffix: "lens", label: "Lens focal length", span: true },
]

function loadCompiledPrompt(text: string, width: number, height: number) {
  const { load, set, setVgl } = useBuilder.getState()
  if (isVglPrompt(text)) {
    const { draft, vgl, extra } = decompileVglPrompt(text, width, height)
    load(draft)
    setVgl(vgl)
    set(extra ? { format: "vgl", extra } : { format: "vgl" })
  } else if (isFlux3Prompt(text)) {
    const { draft, extra } = decompileFlux3Prompt(text, width, height)
    load(draft)
    set(extra ? { format: "flux3", extra } : { format: "flux3" })
  } else {
    const { json, extra } = splitPrompt(text)
    load(decompilePrompt(json, width, height))
    set(extra ? { format: "moss", extra } : { format: "moss" })
  }
}

export function Section({ title, children, className, actions }: { title: string; children: ReactNode; className?: string; actions?: ReactNode }) {
  return (
    <section className={cn("flex flex-col gap-2.5", panelClass(0), className)}>
      <div className="flex min-h-7 items-center justify-between gap-2">
        <h2 className={panelTitleClass(0)}>{title}</h2>
        {actions}
      </div>
      {children}
    </section>
  )
}

export function FieldLabel({ htmlFor, children }: { htmlFor: string; children: ReactNode }) {
  return (
    <label htmlFor={htmlFor} className="text-[0.8rem] font-medium text-foreground/85">
      {children}
    </label>
  )
}

function SizeField({ id, label, value, onChange }: { id: string; label: string; value: number; onChange: (value: number, commit: boolean) => void }) {
  return (
    <div className="flex min-w-0 flex-1 flex-col gap-1">
      <FieldLabel htmlFor={id}>{label}</FieldLabel>
      <NumberField
        id={id}
        value={value}
        min={16}
        step={16}
        format={{ maximumFractionDigits: 0, useGrouping: false }}
        onValueChange={(next) => next !== null && next > 0 && onChange(next, false)}
        onValueCommitted={(next) => next !== null && next > 0 && onChange(next, true)}
      />
    </div>
  )
}

export function ResolutionSection() {
  const { t } = useTranslation()
  const id = useId()
  const width = useBuilder((s) => s.width)
  const height = useBuilder((s) => s.height)
  const mp = useBuilder((s) => s.mp)
  const ar = useBuilder((s) => s.ar)
  const set = useBuilder((s) => s.set)
  const setSize = useBuilder((s) => s.setSize)
  const applyMp = () => {
    const size = resolutionFor(mp, ar)
    if (size) setSize(size.width, size.height, true)
  }
  return (
    <Section title={t("Resolution")}>
      <div className="flex gap-2">
        <SizeField id={`${id}-w`} label={t("Width")} value={width} onChange={(v, commit) => setSize(commit ? round16(v) : v, height, commit)} />
        <SizeField id={`${id}-h`} label={t("Height")} value={height} onChange={(v, commit) => setSize(width, commit ? round16(v) : v, commit)} />
      </div>
      <div className="flex flex-wrap items-end gap-2">
        <div className="flex w-24 shrink-0 flex-col gap-1">
          <FieldLabel htmlFor={`${id}-mp`}>{t("Megapixels")}</FieldLabel>
          <NumberField id={`${id}-mp`} value={mp} min={0.1} step={0.1} format={{ maximumFractionDigits: 2 }} onValueChange={(next) => next !== null && next > 0 && set({ mp: next })} />
        </div>
        <div className="flex w-24 shrink-0 flex-col gap-1">
          <span id={`${id}-ar`} className="text-[0.8rem] font-medium text-foreground/85">
            {t("Aspect ratio")}
          </span>
          <OptionSelect<AspectRatio>
            options={ASPECT_RATIOS.map((value) => ({ value, label: value }))}
            value={ar}
            onValueChange={(next) => set({ ar: next })}
            aria-labelledby={`${id}-ar`}
            className="w-full"
          />
        </div>
        <Button variant="secondary" className="flex-1 basis-auto" onClick={applyMp}>
          <Ratio aria-hidden />
          {t("Set resolution")}
        </Button>
      </div>
    </Section>
  )
}

function LoadPromptDialog({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t, i18n } = useTranslation()
  const id = useId()
  const width = useBuilder((s) => s.width)
  const height = useBuilder((s) => s.height)
  const [text, setText] = useState("")
  const [size, setSize] = useState({ width: 1024, height: 1024 })
  const [error, setError] = useState<unknown>(null)
  const [wasOpen, setWasOpen] = useState(open)
  if (open !== wasOpen) {
    setWasOpen(open)
    if (open) {
      setText("")
      setSize({ width, height })
      setError(null)
    }
  }
  const textRef = useRef<HTMLTextAreaElement>(null)
  const submit = () => {
    if (!text.trim()) return onOpenChange(false)
    try {
      loadCompiledPrompt(text, size.width, size.height)
      onOpenChange(false)
      toast.success(t("Prompt loaded"))
    } catch (err) {
      setError(err)
    }
  }
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-2xl" initialFocus={textRef}>
        <DialogHeader>
          <DialogTitle>{t("Load prompt")}</DialogTitle>
          <DialogDescription>{t("Paste a compiled MOSS-Image, FLUX.3, or Bria Fibo 2.0 VGL prompt (with the size it was made for) or a saved layout draft.")}</DialogDescription>
        </DialogHeader>
        <form
          className="flex flex-col gap-3"
          onSubmit={(e) => {
            e.preventDefault()
            submit()
          }}
        >
          <div className="flex flex-col gap-3 sm:flex-row">
            <Textarea
              aria-label={t("Compiled prompt or layout draft")}
              placeholder={t("Compiled prompt or layout draft")}
              spellCheck={false}
              ref={textRef}
              value={text}
              aria-invalid={error !== null || undefined}
              aria-describedby={error !== null ? `${id}-error` : undefined}
              onChange={(e) => {
                setText(e.target.value)
                setError(null)
              }}
              className="field-sizing-fixed h-64 min-w-0 flex-1 resize-none font-mono text-xs md:text-xs"
            />
            <div className="flex gap-2 sm:w-32 sm:flex-col">
              <SizeField id={`${id}-w`} label={t("Width")} value={size.width} onChange={(w) => setSize((s) => ({ ...s, width: w }))} />
              <SizeField id={`${id}-h`} label={t("Height")} value={size.height} onChange={(h) => setSize((s) => ({ ...s, height: h }))} />
            </div>
          </div>
          {error !== null ? (
            <p id={`${id}-error`} role="alert" className="text-sm break-words text-destructive">
              {draftErrorText(error, i18n.language)}
            </p>
          ) : null}
          <DialogFooter>
            <Button type="submit">{t("Load")}</Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  )
}

export function FileSection() {
  const { t } = useTranslation()
  const load = useBuilder((s) => s.load)
  const [dialog, setDialog] = useState(false)

  const open = async (file: File) => {
    try {
      load(decompilePrompt(await file.text(), Number.NaN, Number.NaN))
      toast.success(t("Layout loaded"))
    } catch (err) {
      toast.error(t("Could not load {{name}}", { name: file.name }), { description: draftErrorText(err) })
    }
  }
  const jsonPicker = useFilePicker((file) => void open(file), { accept: ".json,application/json", testId: "json-builder-file" })

  const loadFrom = (tab: "txt2img" | "img2img") => {
    const target = t(TARGET_NAMES[tab])
    const core = getFormStore(tab).getState().values.core
    const prompt = typeof core?.prompt === "string" ? core.prompt.trim() : ""
    const w = Number(core?.width)
    const h = Number(core?.height)
    if (!prompt) return void toast.error(t("No prompt in {{target}} to load", { target }))
    if (!Number.isFinite(w) || w <= 0 || !Number.isFinite(h) || h <= 0) return void toast.error(t("{{target}} has no usable size", { target }))
    try {
      loadCompiledPrompt(prompt, w, h)
      toast.success(t("Prompt loaded from {{target}}", { target }))
    } catch (err) {
      toast.error(t("Could not load the prompt of {{target}}", { target }), { description: draftErrorText(err) })
    }
  }

  return (
    <Section title={t("Save / load")}>
      <Button variant="secondary" onClick={() => setDialog(true)}>
        <Braces aria-hidden />
        {t("Load prompt…")}
      </Button>
      <div className="@container/files flex flex-col gap-2.5">
        <div className="grid gap-2 @[22rem]/files:grid-cols-2">
          <Button variant="outline" className="min-w-0" onClick={() => loadFrom("txt2img")}>
            <FileInput aria-hidden />
            {t("Load from txt2img")}
          </Button>
          <Button variant="outline" className="min-w-0" onClick={() => loadFrom("img2img")}>
            <FileInput aria-hidden />
            {t("Load from img2img")}
          </Button>
        </div>
        <div className="grid gap-2 @[22rem]/files:grid-cols-2">
          <Button variant="outline" className="min-w-0" onClick={() => downloadJson(buildDraft(useBuilder.getState()), "layout.json")}>
            <FileDown aria-hidden />
            {t("Save JSON")}
          </Button>
          <Button variant="outline" className="min-w-0" onClick={jsonPicker.open}>
            <FileUp aria-hidden />
            {t("Load JSON")}
          </Button>
        </div>
      </div>
      {jsonPicker.input}
      <LoadPromptDialog open={dialog} onOpenChange={setDialog} />
    </Section>
  )
}

export function VglSettings({ id }: { id: string }) {
  const { t } = useTranslation()
  const vgl = useBuilder((s) => s.vgl)
  const setVgl = useBuilder((s) => s.setVgl)
  return (
    <div data-slot="vgl-schema-controls" className="flex flex-col gap-2.5">
      <div className="flex items-baseline gap-2 rounded-r-sm border-l-2 border-l-advice-warn bg-muted/45 px-2.5 py-1.5 text-xs leading-snug">
        <span className="shrink-0 font-mono text-[0.6875rem] font-semibold tracking-tight text-advice-warn">{VGL_LICENSE}</span>
        <span className="min-w-0 flex-1 text-muted-foreground">{t("Bria Fibo 2.0 VGL 2.0 JSON: non-commercial weights (CC BY-NC 4.0) unless commercially licensed.")}</span>
      </div>
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div className="flex min-w-0 flex-col gap-1">
          <span id={`${id}-vgl-medium`} className="text-[0.8rem] font-medium text-foreground/85">
            {t("Style medium")}
          </span>
          <OptionSelect
            size="sm"
            options={VGL_STYLE_MEDIUMS.map((value) => ({ value, label: value }))}
            value={vgl.styleMedium}
            onValueChange={(styleMedium) => setVgl({ styleMedium })}
            aria-labelledby={`${id}-vgl-medium`}
            className="w-full"
          />
        </div>
        {VGL_INPUTS.map(({ key, suffix, label, span }) => (
          <div key={key} className={cn("flex min-w-0 flex-col gap-1", span && "sm:col-span-2")}>
            <FieldLabel htmlFor={`${id}-vgl-${suffix}`}>{t(label)}</FieldLabel>
            <Input id={`${id}-vgl-${suffix}`} title={vgl[key]} value={vgl[key]} onChange={(e) => setVgl({ [key]: e.target.value })} />
          </div>
        ))}
      </div>
    </div>
  )
}

function ItemRow({
  item,
  index,
  active,
  missing,
  onActivate,
  onEditField,
}: {
  item: Item
  index: number
  active: boolean
  missing: ReadonlySet<Missing>
  onActivate: (id: number) => void
  onEditField: (field: EditableField) => void
}) {
  const { t } = useTranslation()
  const id = useId()
  const updateItem = useBuilder((s) => s.updateItem)
  const removeItem = useBuilder((s) => s.removeItem)
  const edit = (field: "caption" | "text") => onEditField({ kind: "item", id: item.id, field })
  const capMiss = missing.has(`item:${item.id}:caption`)
  const txtMiss = missing.has(`item:${item.id}:text`)
  return (
    <li
      data-item={item.id}
      onFocusCapture={() => onActivate(item.id)}
      onPointerDown={() => onActivate(item.id)}
      className={cn("flex flex-col gap-1.5 rounded-md border border-transparent p-2 transition-colors hover:bg-muted/50", active && "border-primary/40 bg-primary/5 hover:bg-primary/5")}
    >
      <div className="flex items-center gap-1.5">
        <span className="w-5 shrink-0 text-center text-xs font-medium tabular-nums" style={{ color: `color-mix(in oklch, ${itemColor(index)} 45%, var(--foreground))` }} aria-hidden>
          {index + 1}
        </span>
        <Segmented<Label>
          size="sm"
          aria-label={t("Item type")}
          className="flex-1"
          options={LABELS.map((value) => ({ value, label: t(LABEL_NAMES[value]) }))}
          value={item.label}
          onValueChange={(label) => updateItem(item.id, { label })}
        />
        <Button size="icon-xs" variant="ghost" aria-label={t("Remove item {{n}}", { n: index + 1 })} title={t("Remove")} onClick={() => removeItem(item.id)}>
          <X aria-hidden />
        </Button>
      </div>
      <div className="flex items-start gap-1">
        <Textarea
          aria-label={t("Caption of item {{n}}", { n: index + 1 })}
          placeholder={t("Caption")}
          rows={1}
          className="min-h-8 min-w-0 flex-1 py-1.5"
          aria-invalid={capMiss || undefined}
          aria-describedby={capMiss ? errorTextId(missingMessageId(`item:${item.id}:caption`)) : undefined}
          value={item.caption}
          onChange={(e) => updateItem(item.id, { caption: e.target.value })}
          onDoubleClick={() => edit("caption")}
        />
        <Button size="icon-xs" variant="ghost" className="self-center" aria-label={t("Edit the caption of item {{n}} in the field editor", { n: index + 1 })} title={t("Open in the field editor")} onClick={() => edit("caption")}>
          <Pencil aria-hidden />
        </Button>
      </div>
      {capMiss ? <FieldError id={missingMessageId(`item:${item.id}:caption`)} message={t("Required")} /> : null}
      {item.label === "text" ? (
        <div className="flex items-center gap-1">
          <Input
            aria-label={t("Text to render of item {{n}}", { n: index + 1 })}
            className="min-w-0 flex-1"
            placeholder={t("Text to render")}
            aria-invalid={txtMiss || undefined}
            aria-describedby={txtMiss ? errorTextId(missingMessageId(`item:${item.id}:text`)) : undefined}
            value={item.text}
            onChange={(e) => updateItem(item.id, { text: e.target.value })}
            onDoubleClick={() => edit("text")}
          />
          <Button size="icon-xs" variant="ghost" aria-label={t("Edit the text of item {{n}} in the field editor", { n: index + 1 })} title={t("Open in the field editor")} onClick={() => edit("text")}>
            <Pencil aria-hidden />
          </Button>
        </div>
      ) : null}
      {item.label === "text" && txtMiss ? <FieldError id={missingMessageId(`item:${item.id}:text`)} message={t("Required")} /> : null}
      <div className="grid grid-cols-4 gap-1.5" role="group" aria-label={t("Box of item {{n}}", { n: index + 1 })}>
        {CORNERS.map((corner, i) => (
          <div key={corner} className="flex min-w-0 items-center gap-1">
            <label htmlFor={`${id}-${corner}`} className="text-[0.6875rem] text-muted-foreground">
              {corner}
            </label>
            <NumberField
              id={`${id}-${corner}`}
              size="sm"
              steppers={false}
              className="flex-1"
              value={item.bbox[i]!}
              format={{ maximumFractionDigits: 2, useGrouping: false }}
              onValueChange={(next) => {
                if (next === null) return
                const bbox = [...item.bbox] as Box
                bbox[i] = next
                updateItem(item.id, { bbox })
              }}
            />
          </div>
        ))}
      </div>
    </li>
  )
}

export function ItemsSection({
  activeId,
  onActivate,
  onEditField,
  missing,
  expanded,
  onToggleExpand,
}: {
  activeId: number | null
  onActivate: (id: number) => void
  onEditField: (field: EditableField) => void
  missing: ReadonlySet<Missing>
  expanded: boolean
  onToggleExpand: () => void
}) {
  const { t } = useTranslation()
  const items = useBuilder((s) => s.items)
  const addItem = useBuilder((s) => s.addItem)
  const clearItems = useBuilder((s) => s.clearItems)
  const expandLabel = expanded ? t("Collapse the item list") : t("Expand the item list")
  return (
    <Section
      title={t("Items")}
      className={cn("min-h-0", expanded ? "flex-1" : "lg:min-h-48 lg:flex-1")}
      actions={
        <div className="flex items-center gap-1">
          <Button size="sm" variant="secondary" onClick={addItem}>
            <Plus aria-hidden />
            {t("Add item")}
          </Button>
          <Button size="sm" variant="ghost" onClick={clearItems}>
            <Trash2 aria-hidden />
            {t("Clear all")}
          </Button>
          <Button size="icon-sm" variant="ghost" aria-expanded={expanded} aria-label={expandLabel} title={expandLabel} onClick={onToggleExpand}>
            <Expand aria-hidden />
          </Button>
        </div>
      }
    >
      <ul className="-mr-1 flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto pr-1" aria-label={t("Items")}>
        {items.map((item, index) => (
          <ItemRow key={item.id} item={item} index={index} active={item.id === activeId} missing={missing} onActivate={onActivate} onEditField={onEditField} />
        ))}
      </ul>
    </Section>
  )
}
