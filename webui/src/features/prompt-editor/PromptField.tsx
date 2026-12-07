/** Form-bound prompt input: label, modified dot, PUP trigger, token counter, CodeMirror editor, bracket summary, image drops. */
import { ImageDown } from "@/components/icons"
import { type DragEvent, type ReactNode, type Ref, Suspense, useEffect, useId, useImperativeHandle, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { useDebouncedValue } from "@/lib/use-debounced-value"
import { useKeyboardHints } from "@/lib/use-media-query"
import { cn } from "@/lib/utils"
import { describedBy, hintRef, infoTextId } from "@/ui/a11y"
import { FieldError, ModifiedDot } from "@/ui/Field"
import { useForm, useParam } from "@/ui/hooks"
import { placeholderText } from "@/ui/placeholder"
import type { TextNode } from "@/ui/schema"
import { registerActivePrompt } from "./active-editor"
import type { PromptKind } from "./facets"
import { LazyPromptEditor, type PromptEditorHandle } from "./index"
import { PromptDecorators } from "./PromptDecorators"
import { PupTrigger } from "./PupTrigger"
import { TokenCounter } from "./TokenCounter"
import { bracketProblems } from "./tokenize"

type PromptFieldProps = {
  node: TextNode
  kind?: PromptKind
  steps?: number
  styles?: readonly string[]
  actions?: ReactNode
  onDropImage?: (file: File) => void
  editorRef?: Ref<PromptEditorHandle>
  minLines?: number
  className?: string
}

function BracketSummary({ id, value }: { id: string; value: string }) {
  const { t } = useTranslation()
  const problems = bracketProblems(useDebouncedValue(value, 600))
  return (
    <p id={id} role="status" aria-live="polite" className="text-xs leading-snug text-[color-mix(in_oklch,var(--warning)_65%,var(--foreground))] empty:hidden">
      {problems.length > 0 ? t("Unbalanced brackets: {{count}}", { count: problems.length }) : null}
    </p>
  )
}

export function PromptField({ node, kind = "positive", steps, styles, actions, onDropImage, editorRef, minLines, className }: PromptFieldProps) {
  const { t } = useTranslation()
  const id = useId()
  const param = useParam<string>(node)
  const { formId } = useForm()
  const value = typeof param.value === "string" ? param.value : ""
  const label = t(param.label)
  const placeholder = placeholderText(t, node.placeholder, useKeyboardHints())
  const lines = minLines ?? Math.max(node.lines ?? 2, 2)
  const [dragging, setDragging] = useState(false)
  const depth = useRef(0)
  const bracketId = `${id}-brackets`
  const handle = useRef<PromptEditorHandle | null>(null)
  const makeProxy = (): PromptEditorHandle => ({
    focus: () => handle.current?.focus(),
    insertText: (text) => handle.current?.insertText(text),
    view: () => handle.current?.view() ?? null,
  })
  useEffect(() => {
    if (kind !== "positive") return
    registerActivePrompt(formId, makeProxy())
    return () => registerActivePrompt(formId, null)
  }, [formId, kind])
  useImperativeHandle(editorRef, makeProxy, [])

  const ariaDescribedBy = describedBy(id, param.info, param.error, hintRef(id, param.hint), bracketId)
  const hasImage = (e: DragEvent) => [...e.dataTransfer.items].some((it) => it.kind === "file" && it.type.startsWith("image/"))
  const dropImages = (files: File[]) => { if (files[0]) onDropImage?.(files[0]) }

  return (
    <div
      className={cn("group/field relative flex min-w-0 flex-col gap-1.5", className)}
      data-invalid={param.error ? true : undefined}
      onDragEnter={(e) => { if (onDropImage && hasImage(e)) { depth.current++; setDragging(true) } }}
      onDragLeave={() => { depth.current = Math.max(0, depth.current - 1); if (depth.current === 0) setDragging(false) }}
      onDragOver={(e) => { if (onDropImage && hasImage(e)) e.preventDefault() }}
      onDrop={(e) => {
        depth.current = 0
        setDragging(false)
        if (!onDropImage || e.defaultPrevented) return
        const files = [...e.dataTransfer.files].filter((f) => f.type.startsWith("image/"))
        if (!files.length) return
        e.preventDefault()
        dropImages(files)
      }}
    >
      <div className="flex min-h-6 items-center gap-1.5">
        <label id={`${id}-label`} htmlFor={id} className="truncate text-[0.8rem] leading-5 font-medium text-foreground/85 select-none">{label}</label>
        {param.modified ? <ModifiedDot onReset={param.reset} defaultValue={param.defaultValue} label={label} disabled={!param.enabled} /> : null}
        <div className="ml-auto flex shrink-0 items-center gap-1">
          {kind === "positive" ? <PupTrigger value={value} setValue={param.setValue} disabled={!param.enabled} /> : null}
          {actions}
          <TokenCounter text={value} steps={steps} styles={styles} negative={kind === "negative"} />
        </div>
      </div>
      <PromptDecorators value={value} setValue={param.setValue} kind={kind} editor={() => handle.current} label={label || node.name} disabled={!param.enabled} fieldId={id} main>
        <Suspense fallback={<div aria-hidden className="rounded-sm bg-field" style={{ minHeight: `${lines * 1.25 + 0.9}rem` }} />}>
          <LazyPromptEditor
            ref={handle} id={id} kind={kind} scope={{ form: formId, extension: false }} value={value} onChange={param.setValue}
            placeholder={placeholder} disabled={!param.enabled} minLines={lines} maxLines={node.max_lines ?? 16}
            ariaLabel={label || node.name} ariaDescribedBy={ariaDescribedBy} ariaInvalid={param.error ? true : undefined}
            onDropFiles={onDropImage ? dropImages : undefined}
          />
        </Suspense>
      </PromptDecorators>
      <BracketSummary id={bracketId} value={value} />
      {param.info ? <p id={infoTextId(id)} className="text-xs leading-snug text-muted-foreground">{t(param.info)}</p> : null}
      {param.error ? <FieldError id={id} message={param.error} /> : null}
      {dragging ? (
        <div aria-hidden className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center gap-2 rounded-lg border-2 border-dashed border-primary bg-background text-sm font-medium text-primary">
          <ImageDown className="size-4" />{t("Drop an image to read its parameters")}
        </div>
      ) : null}
    </div>
  )
}
