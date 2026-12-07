import { Suspense, use, useRef } from "react"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { useKeyboardHints } from "@/lib/use-media-query"
import { PromptDecorators } from "@/features/prompt-editor/PromptDecorators"
import type { PromptEditorHandle } from "@/features/prompt-editor/PromptEditor"
import { FormContext, useFieldParam } from "../hooks"
import { ParamField } from "../Field"
import { placeholderText } from "../placeholder"
import type { TextNode } from "../schema"
import { retryableLazy } from "@/lib/retryable-lazy"

// CodeMirror is a separate chunk, fetched when the first prompt field mounts.
const PromptEditor = retryableLazy(() => import("../prompt/PromptEditor"))

const LINE_HEIGHT_REM = 1.25

export function Text({ node }: { node: TextNode }) {
  const field = useFieldParam<string>(node)
  const { id, param, label, fallbackName, disabled, describedBy: ariaDescribedBy, t } = field
  const value = typeof param.value === "string" ? param.value : ""
  const placeholder = placeholderText(t, node.placeholder, useKeyboardHints())
  const lines = Math.max(1, node.lines ?? 1)
  const invalid = param.error ? true : undefined
  const handle = useRef<PromptEditorHandle | null>(null)
  const formId = use(FormContext)?.formId ?? null

  let control
  if (node.prompt) {
    const minHeight = `${Math.max(lines, 2) * LINE_HEIGHT_REM + 1}rem`
    const kind = /negative/i.test(node.name) ? ("negative" as const) : ("positive" as const)
    control = (
      <PromptDecorators
        value={value}
        setValue={param.setValue}
        kind={kind}
        editor={() => handle.current}
        label={label || fallbackName}
        disabled={disabled}
        fieldId={id}
      >
        <Suspense
          fallback={<div aria-hidden className="rounded-sm bg-field" style={{ minHeight }} />}
        >
          <PromptEditor
            ref={handle}
            kind={kind}
            scope={{ form: formId, extension: true }}
            id={id}
            value={value}
            onChange={param.setValue}
            placeholder={placeholder}
            disabled={disabled}
            minLines={lines}
            maxLines={node.max_lines ?? undefined}
            ariaLabel={label || fallbackName}
            ariaDescribedBy={ariaDescribedBy}
            ariaInvalid={invalid}
          />
        </Suspense>
      </PromptDecorators>
    )
  } else if (lines === 1) {
    control = (
      <Input
        id={id}
        value={value}
        placeholder={placeholder}
        onChange={(event) => param.setValue(event.target.value)}
        disabled={disabled}
        aria-label={label ? undefined : fallbackName}
        aria-describedby={ariaDescribedBy}
        aria-invalid={invalid}
        spellCheck={false}
      />
    )
  } else {
    control = (
      <Textarea
        id={id}
        value={value}
        placeholder={placeholder}
        onChange={(event) => param.setValue(event.target.value)}
        disabled={disabled}
        aria-label={label ? undefined : fallbackName}
        aria-describedby={ariaDescribedBy}
        aria-invalid={invalid}
        spellCheck={false}
        className="resize-y"
        style={{
          minHeight: `${lines * LINE_HEIGHT_REM + 1}rem`,
          maxHeight: node.max_lines ? `${node.max_lines * LINE_HEIGHT_REM + 1}rem` : undefined,
        }}
      />
    )
  }

  return (
    <ParamField field={field} labelFor={!node.prompt}>
      {control}
    </ParamField>
  )
}
