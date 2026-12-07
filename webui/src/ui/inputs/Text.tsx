import { Suspense, use, useRef } from "react"
import { Input } from "@/components/ui/input"
import { Textarea } from "@/components/ui/textarea"
import { LazyPromptEditor as PromptEditor, type PromptEditorHandle } from "@/features/prompt-editor"
import { PromptDecorators } from "@/features/prompt-editor/PromptDecorators"
import { useKeyboardHints } from "@/lib/use-media-query"
import { placeholderText } from "../a11y"
import { ParamField } from "../Field"
import { FormContext, useFieldParam } from "../hooks"
import type { TextNode } from "../schema"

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

  const common = {
    id,
    value,
    placeholder,
    disabled,
    spellCheck: false,
    "aria-label": label ? undefined : fallbackName,
    "aria-describedby": ariaDescribedBy,
    "aria-invalid": invalid,
    onChange: (event: { target: { value: string } }) => param.setValue(event.target.value),
  }

  let control
  if (node.prompt) {
    const minHeight = `${Math.max(lines, 2) * LINE_HEIGHT_REM + 1}rem`
    const kind = /negative/i.test(node.name) ? ("negative" as const) : ("positive" as const)
    control = (
      <PromptDecorators value={value} setValue={param.setValue} kind={kind} editor={() => handle.current} label={label || fallbackName} disabled={disabled} fieldId={id}>
        <Suspense fallback={<div aria-hidden className="rounded-sm bg-field" style={{ minHeight }} />}>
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
    control = <Input {...common} />
  } else {
    control = (
      <Textarea
        {...common}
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
