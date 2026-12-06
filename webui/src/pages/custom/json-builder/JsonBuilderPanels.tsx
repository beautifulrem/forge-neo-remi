/** Shared section chrome, resolution controls, VGL settings, and save/load panels for JSON Builder. */
import { Braces, FileDown, FileInput, FileUp, Ratio } from "@/components/icons"
import { type ReactNode, useId, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import type { FormTab } from "@/api/types"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { Input } from "@/components/ui/input"
import { NumberField } from "@/components/ui/number-field"
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select"
import { Textarea } from "@/components/ui/textarea"
import { cn } from "@/lib/utils"
import { getFormStore } from "@/ui/form-store"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"
import { decompilePrompt, splitPrompt } from "./decompile"
import { ASPECT_RATIOS, type AspectRatio, buildDraft, resolutionFor, round16 } from "./draft"
import { draftErrorText } from "./draft-text"
import { decompileFlux3Prompt, isFlux3Prompt } from "./flux3"
import { useBuilder } from "./store"
import { decompileVglPrompt, isVglPrompt, VGL_LICENSE, VGL_STYLE_MEDIUMS } from "./vgl"

const TARGET_NAMES: Record<Extract<FormTab, "txt2img" | "img2img">, string> = { txt2img: "txt2img", img2img: "img2img" }

/** Decompile a MOSS, FLUX.3, or VGL compiled prompt into the builder store. */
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
    // an inspector panel, not a card (`ui/layout/panel.ts`)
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
        <SizeField id={`${id}-w`} label={t("Width")} value={width} onChange={(v, commit) => (commit ? setSize(round16(v), height, true) : setSize(v, height))} />
        <SizeField id={`${id}-h`} label={t("Height")} value={height} onChange={(v, commit) => (commit ? setSize(width, round16(v), true) : setSize(width, v))} />
      </div>
      {/* the button drops under the fields where the card is too narrow for all three */}
      <div className="flex flex-wrap items-end gap-2">
        <div className="flex w-24 shrink-0 flex-col gap-1">
          <FieldLabel htmlFor={`${id}-mp`}>{t("Megapixels")}</FieldLabel>
          <NumberField id={`${id}-mp`} value={mp} min={0.1} step={0.1} format={{ maximumFractionDigits: 2 }} onValueChange={(next) => next !== null && next > 0 && set({ mp: next })} />
        </div>
        <div className="flex w-24 shrink-0 flex-col gap-1">
          <span id={`${id}-ar`} className="text-[0.8rem] font-medium text-foreground/85">
            {t("Aspect ratio")}
          </span>
          <Select<AspectRatio> items={ASPECT_RATIOS.map((value) => ({ value, label: value }))} value={ar} onValueChange={(next) => next !== null && set({ ar: next })}>
            <SelectTrigger aria-labelledby={`${id}-ar`} className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {ASPECT_RATIOS.map((value) => (
                <SelectItem key={value} value={value}>
                  {value}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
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
  // what was thrown, said at render in the language shown (`draftErrorText`)
  const [error, setError] = useState<unknown>(null)
  const [wasOpen, setWasOpen] = useState(open)
  if (open !== wasOpen) {
    setWasOpen(open)
    if (open) {
      // Each opening starts empty, sized like the current canvas (upstream).
      setText("")
      setSize({ width, height })
      setError(null)
    }
  }
  const submit = () => {
    if (text.trim() === "") {
      onOpenChange(false)
      return
    }
    try {
      loadCompiledPrompt(text, size.width, size.height)
      onOpenChange(false)
      toast.success(t("Prompt loaded"))
    } catch (err) {
      setError(err)
    }
  }
  // the text box takes the focus through the dialog (`initialFocus`): `autoFocus` made it the place
  // to give the focus back to on close, and the focus was left on the page
  const textRef = useRef<HTMLTextAreaElement>(null)
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-2xl" initialFocus={textRef}>
        <DialogHeader>
          <DialogTitle>{t("Load prompt")}</DialogTitle>
          <DialogDescription>{t("Paste a compiled MOSS-Image, FLUX.3, or Bria Fibo 2.0 VGL prompt (with the size it was made for) or a saved layout draft.")}</DialogDescription>
        </DialogHeader>
        <form
          className="flex flex-col gap-3"
          onSubmit={(event) => {
            event.preventDefault()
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
              onChange={(event) => {
                setText(event.target.value)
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
  const fileInput = useRef<HTMLInputElement>(null)
  const [dialog, setDialog] = useState(false)

  const save = () => {
    const blob = new Blob([`${JSON.stringify(buildDraft(useBuilder.getState()), null, 2)}\n`], { type: "application/json" })
    const url = URL.createObjectURL(blob)
    const link = document.createElement("a")
    link.href = url
    link.download = "layout.json"
    document.body.append(link)
    link.click()
    link.remove()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const open = async (file: File) => {
    try {
      load(decompilePrompt(await file.text(), Number.NaN, Number.NaN))
      toast.success(t("Layout loaded"))
    } catch (err) {
      toast.error(t("Could not load {{name}}", { name: file.name }), { description: draftErrorText(err) })
    }
  }

  /** Upstream's "Load from Prompt": the compiled prompt and the size of a generation form, back into the draft. */
  const loadFrom = (tab: "txt2img" | "img2img") => {
    const target = t(TARGET_NAMES[tab])
    const core = getFormStore(tab).getState().values.core
    const prompt = typeof core?.prompt === "string" ? core.prompt.trim() : ""
    const w = Number(core?.width)
    const h = Number(core?.height)
    if (prompt === "") return void toast.error(t("No prompt in {{target}} to load", { target }))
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
      {/* pairs side by side only where both labels fit (the half-width column of a phone held sideways is too narrow in English): never a pair pushed out of the column */}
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
          <Button variant="outline" className="min-w-0" onClick={save}>
            <FileDown aria-hidden />
            {t("Save JSON")}
          </Button>
          <Button variant="outline" className="min-w-0" onClick={() => fileInput.current?.click()}>
            <FileUp aria-hidden />
            {t("Load JSON")}
          </Button>
        </div>
      </div>
      <input
        ref={fileInput}
        type="file"
        accept=".json,application/json"
        hidden
        data-testid="json-builder-file"
        onChange={(event) => {
          const file = event.target.files?.[0]
          event.target.value = ""
          if (file) void open(file)
        }}
      />
      <LoadPromptDialog open={dialog} onOpenChange={setDialog} />
    </Section>
  )
}

export function VglSettings({ id }: { id: string }) {
  const { t } = useTranslation()
  const vgl = useBuilder((s) => s.vgl)
  const setVgl = useBuilder((s) => s.setVgl)
  const mediumItems = VGL_STYLE_MEDIUMS.map((value) => ({ value, label: value }))

  return (
    <div data-slot="vgl-schema-controls" className="flex flex-col gap-2.5">
      <div className="flex items-baseline gap-2 rounded-r-sm border-l-2 border-l-advice-warn bg-muted/45 px-2.5 py-1.5 text-xs leading-snug">
        <span className="shrink-0 font-mono text-[0.6875rem] font-semibold tracking-tight text-advice-warn">{VGL_LICENSE}</span>
        <span className="min-w-0 flex-1 text-muted-foreground">
          {t("Bria Fibo 2.0 VGL 2.0 JSON: non-commercial weights (CC BY-NC 4.0) unless commercially licensed.")}
        </span>
      </div>
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <div className="flex min-w-0 flex-col gap-1">
          <span id={`${id}-vgl-medium`} className="text-[0.8rem] font-medium text-foreground/85">
            {t("Style medium")}
          </span>
          <Select<string> items={mediumItems} value={vgl.styleMedium} onValueChange={(next) => next && setVgl({ styleMedium: next })}>
            <SelectTrigger aria-labelledby={`${id}-vgl-medium`} size="sm" className="w-full">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {mediumItems.map((item) => (
                <SelectItem key={item.value} value={item.value}>
                  {item.label}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        </div>
        <div className="flex min-w-0 flex-col gap-1">
          <FieldLabel htmlFor={`${id}-vgl-light`}>{t("Lighting")}</FieldLabel>
          <Input id={`${id}-vgl-light`} title={vgl.lightingConditions} value={vgl.lightingConditions} onChange={(e) => setVgl({ lightingConditions: e.target.value })} />
        </div>
        <div className="flex min-w-0 flex-col gap-1 sm:col-span-2">
          <FieldLabel htmlFor={`${id}-vgl-bg`}>{t("Background setting")}</FieldLabel>
          <Input id={`${id}-vgl-bg`} title={vgl.backgroundSetting} value={vgl.backgroundSetting} onChange={(e) => setVgl({ backgroundSetting: e.target.value })} />
        </div>
        <div className="flex min-w-0 flex-col gap-1">
          <FieldLabel htmlFor={`${id}-vgl-mood`}>{t("Mood and atmosphere")}</FieldLabel>
          <Input id={`${id}-vgl-mood`} title={vgl.moodAtmosphere} value={vgl.moodAtmosphere} onChange={(e) => setVgl({ moodAtmosphere: e.target.value })} />
        </div>
        <div className="flex min-w-0 flex-col gap-1">
          <FieldLabel htmlFor={`${id}-vgl-angle`}>{t("Camera angle")}</FieldLabel>
          <Input id={`${id}-vgl-angle`} title={vgl.cameraAngle} value={vgl.cameraAngle} onChange={(e) => setVgl({ cameraAngle: e.target.value })} />
        </div>
        <div className="flex min-w-0 flex-col gap-1 sm:col-span-2">
          <FieldLabel htmlFor={`${id}-vgl-lens`}>{t("Lens focal length")}</FieldLabel>
          <Input id={`${id}-vgl-lens`} title={vgl.lensFocalLength} value={vgl.lensFocalLength} onChange={(e) => setVgl({ lensFocalLength: e.target.value })} />
        </div>
      </div>
    </div>
  )
}
