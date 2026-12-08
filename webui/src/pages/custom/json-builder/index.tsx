/** JSON Builder visual prompt editor page (MOSS-Image, FLUX.3, Bria Fibo 2.0 VGL). */
import { ClipboardCopy, Images, Pencil, Sparkles } from "@/components/icons"
import { useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { LazyBoundary } from "@/components/LazyBoundary"
import { Segmented } from "@/components/Segmented"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { failureText } from "@/features/errors/error-text"
import { copyWithToast } from "@/features/gallery/files"
import { deliver } from "@/features/send-to/send-to"
import { retryableLazy } from "@/lib/retryable-lazy"
import { usePinnedBar } from "@/lib/use-pinned-bar"
import type { CustomPageProps } from "@/pages/ext"
import { errorTextId } from "@/ui/a11y"
import { FieldError } from "@/ui/Field"
import { getFormStore } from "@/ui/form-store"
import { lockNote } from "@/ui/locks"
import { FieldLabel, FileSection, ItemsSection, ResolutionSection, Section, VglSettings } from "./JsonBuilderPanels"
import { LayoutCanvas } from "./LayoutCanvas"
import {
  CANVAS_TYPES,
  type CanvasType,
  draftErrorText,
  type EditableField,
  finalPrompt,
  type Missing,
  missingFields,
  missingMessageId,
  PROMPT_FORMAT_NAMES,
  PROMPT_FORMATS,
  type PromptFormat,
  sizeLimit,
} from "./model"
import { useBuilder } from "./store"

const FieldEditor = retryableLazy(() => import("./FieldEditor").then((m) => ({ default: m.FieldEditor })))
const CANVAS_NAMES: Record<CanvasType, string> = { single: "Single", multi_panel: "Multi-panel", collage: "Collage" }
const TARGET_NAMES = { txt2img: "txt2img", img2img: "img2img" } as const

function SummarySection({ missing, onEditField }: { missing: ReadonlySet<Missing>; onEditField: (field: EditableField) => void }) {
  const { t } = useTranslation()
  const id = useId()
  const caption = useBuilder((s) => s.caption)
  const meta = useBuilder((s) => s.meta)
  const extra = useBuilder((s) => s.extra)
  const canvas = useBuilder((s) => s.canvas)
  const format = useBuilder((s) => s.format)
  const set = useBuilder((s) => s.set)
  return (
    <Section title={t("Summary")}>
      <Segmented<PromptFormat>
        aria-label={t("Prompt format")}
        className="w-full"
        options={PROMPT_FORMATS.map((value) => ({ value, label: PROMPT_FORMAT_NAMES[value] }))}
        value={format}
        onValueChange={(value) => set({ format: value })}
      />
      {format === "flux3" ? (
        <p className="text-xs text-muted-foreground">{t("FLUX.3 layout: a caption citing every item as <id>, then the boxes on a 0-1000 grid (any output size).")}</p>
      ) : format === "vgl" ? (
        <VglSettings id={id} />
      ) : (
        <Segmented<CanvasType>
          aria-label={t("Canvas type")}
          className="w-full"
          options={CANVAS_TYPES.map((value) => ({ value, label: t(CANVAS_NAMES[value]) }))}
          value={canvas}
          onValueChange={(value) => set({ canvas: value })}
        />
      )}
      <div className="flex flex-col gap-1">
        <div className="flex items-center gap-1">
          <FieldLabel htmlFor={`${id}-caption`}>{t("Caption")}</FieldLabel>
          <Button size="icon-xs" variant="ghost" aria-label={t("Edit the summary caption in the field editor")} title={t("Open in the field editor")} onClick={() => onEditField({ kind: "summary" })}>
            <Pencil aria-hidden />
          </Button>
        </div>
        <Textarea
          id={`${id}-caption`}
          rows={2}
          className="min-h-14"
          placeholder={t("The whole picture in a sentence or two")}
          aria-invalid={missing.has("caption") || undefined}
          aria-describedby={missing.has("caption") ? errorTextId(missingMessageId("caption")) : undefined}
          value={caption}
          onChange={(e) => set({ caption: e.target.value })}
          onDoubleClick={() => onEditField({ kind: "summary" })}
        />
        {missing.has("caption") ? <FieldError id={missingMessageId("caption")} message={t("Required")} /> : null}
      </div>
      <div className="flex gap-2">
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <FieldLabel htmlFor={`${id}-meta`}>{t("Meta")}</FieldLabel>
          <Input id={`${id}-meta`} placeholder={t("Tags, comma separated")} value={meta} onChange={(e) => set({ meta: e.target.value })} />
        </div>
        <div className="flex min-w-0 flex-1 flex-col gap-1">
          <FieldLabel htmlFor={`${id}-extra`}>{t("Extra")}</FieldLabel>
          <Input id={`${id}-extra`} placeholder={t("e.g. a LoRA")} title={t("Added after the compiled prompt")} value={extra} onChange={(e) => set({ extra: e.target.value })} />
        </div>
      </div>
    </Section>
  )
}

export default function JsonBuilderPage(_props: CustomPageProps) {
  const { t } = useTranslation()
  const [activeId, setActiveId] = useState<number | null>(null)
  const [showMissing, setShowMissing] = useState(false)
  const [itemsExpanded, setItemsExpanded] = useState(false)
  const sendBarRef = usePinnedBar("bottom")
  const [editField, setEditField] = useState<EditableField | null>(null)
  const state = useBuilder()
  const missing = showMissing ? missingFields(state) : new Set<Missing>()

  const compile = (): string | null => {
    const empty = missingFields(state)
    if (empty.size > 0) {
      if (empty.has("caption")) setItemsExpanded(false)
      setShowMissing(true)
      toast.error(t("Fill in the highlighted fields"))
      return null
    }
    setShowMissing(false)
    try {
      return finalPrompt(state)
    } catch (err) {
      toast.error(t("Could not build the prompt"), { description: draftErrorText(err) })
      return null
    }
  }

  const send = (tab: "txt2img" | "img2img") => {
    const prompt = compile()
    if (prompt === null) return
    const target = t(TARGET_NAMES[tab])
    const { width, height } = state
    deliver(tab, [{ owner: "core", values: { prompt, width, height } }])
      .then(({ count, locked }) => {
        const note = lockNote(getFormStore(tab).getState().index, locked)
        if (count === 0 && !note) return void toast.error(t("Could not send to {{target}}", { target }))
        const described = note ? { description: note } : undefined
        const limit = sizeLimit(tab, width, height)
        if (limit === null) toast.success(t("Sent to {{target}}", { target }), described)
        else toast.warning(t("Sent to {{target}}, but it accepts at most {{max}} px per side: change the size before generating", { target, max: limit }), described)
      })
      .catch((err: unknown) => toast.error(t("Could not send to {{target}}", { target }), { description: failureText(err) }))
  }

  const copy = () => {
    const prompt = compile()
    if (prompt !== null) void copyWithToast(prompt)
  }

  return (
    <div className="h-full overflow-y-auto max-lg:[container-type:size] lg:overflow-hidden" data-scroll-root>
      <div className="flex min-h-full flex-col gap-3 p-3 sm:p-4 lg:h-full lg:flex-row">
        <LayoutCanvas
          className="h-[60vh] max-h-[min(75vh,calc(100cqh-var(--pinned-bottom,0px)-var(--spacing)*4))] min-h-[min(16rem,max(10rem,calc(100cqh-var(--pinned-bottom,0px)-var(--spacing)*4)))] shrink-0 lg:h-auto lg:max-h-none lg:min-h-0 lg:flex-1 lg:shrink"
          activeId={activeId}
          onActivate={setActiveId}
          onEditField={setEditField}
          missing={missing}
        />
        <div className="contents lg:-mx-1 lg:flex lg:min-h-0 lg:w-[calc(26rem+0.5rem)] lg:shrink-0 lg:flex-col lg:gap-3 lg:overflow-y-auto lg:px-1 xl:w-[calc(30rem+0.5rem)]">
          {itemsExpanded ? null : (
            <>
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-1">
                <ResolutionSection />
                <FileSection />
              </div>
              <SummarySection missing={missing} onEditField={setEditField} />
            </>
          )}
          <ItemsSection activeId={activeId} onActivate={setActiveId} onEditField={setEditField} missing={missing} expanded={itemsExpanded} onToggleExpand={() => setItemsExpanded((v) => !v)} />
          <div ref={sendBarRef} className="sticky bottom-0 z-10 flex gap-2 border-t border-border/70 bg-background py-2 md:pb-[max(0.5rem,env(safe-area-inset-bottom))] lg:border-t-0 lg:pt-2 lg:pb-[env(safe-area-inset-bottom)]" data-toast-obstacle>
            <Button variant="glow" className="flex-1 font-semibold" onClick={() => send("txt2img")}>
              <Sparkles aria-hidden />
              {t("Send to txt2img")}
            </Button>
            <Button variant="secondary" className="flex-1" onClick={() => send("img2img")}>
              <Images aria-hidden />
              {t("Send to img2img")}
            </Button>
            <Button size="icon" variant="outline" aria-label={t("Copy prompt")} title={t("Copy prompt")} onClick={copy}>
              <ClipboardCopy aria-hidden />
            </Button>
          </div>
        </div>
      </div>
      {editField ? (
        <LazyBoundary resetKey={editField} errorMessage={t("The dialog could not be shown")} onError={() => setEditField(null)}>
          <FieldEditor key={editField.kind === "summary" ? "summary" : `${editField.id}:${editField.field}`} field={editField} onClose={() => setEditField(null)} />
        </LazyBoundary>
      ) : null}
    </div>
  )
}
