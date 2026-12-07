import { useState } from "react"
import { Textarea } from "@/components/ui/textarea"
import { ParamField } from "../Field"
import { useFieldParam } from "../hooks"
import type { InputNode } from "../schema"

/** JSON escape hatch: edited as text, committed whenever it parses. */
export function JsonInput({ node }: { node: InputNode }) {
  const field = useFieldParam<unknown>(node)
  const { id, param, label, fallbackName, disabled, t } = field
  const [draft, setDraft] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const text = draft ?? JSON.stringify(param.value ?? null, null, 2)
  const ariaDescribedBy = field.describe(error ? `${id}-parse` : undefined)

  return (
    <ParamField
      field={field}
      onReset={() => {
        setDraft(null)
        setError(null)
        param.reset()
      }}
    >
      <Textarea
        id={id}
        value={text}
        spellCheck={false}
        aria-label={label ? undefined : fallbackName}
        aria-invalid={error !== null || Boolean(param.error)}
        aria-describedby={ariaDescribedBy}
        onChange={(event) => {
          setDraft(event.target.value)
          try {
            param.setValue(JSON.parse(event.target.value))
            setError(null)
          } catch (e) {
            setError(e instanceof Error ? e.message : String(e))
          }
        }}
        onBlur={() => error === null && setDraft(null)}
        disabled={disabled}
        className="min-h-20 font-mono text-xs"
      />
      {error ? (
        <p id={`${id}-parse`} role="alert" className="text-xs text-destructive">
          {t("{{label}}: ", { label: t("Invalid JSON") })}{error}
        </p>
      ) : null}
    </ParamField>
  )
}
