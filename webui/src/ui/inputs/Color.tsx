import { useState } from "react"
import { Input } from "@/components/ui/input"
import { errorTextId } from "../a11y"
import { FieldCheck, ParamField } from "../Field"
import { useFieldParam } from "../hooks"
import type { ColorNode } from "../schema"
import { isHexColor } from "../values"

/** #rgb → #rrggbb; strips alpha (the native picker has none). */
function toPickerValue(color: string): string {
  if (/^#[0-9a-f]{3}$/i.test(color)) return `#${[...color.slice(1)].map((c) => c + c).join("")}`
  return color.slice(0, 7)
}

/** Native colour picker swatch plus a hex field (accepts #rgb, #rrggbb, #rrggbbaa). */
export function Color({ node }: { node: ColorNode }) {
  const field = useFieldParam<string>(node)
  const { id, param, label, fallbackName, disabled, t } = field
  const value = isHexColor(param.value) ? param.value : "#000000"
  const [draft, setDraft] = useState<string | null>(null)
  // the text typed does not parse (the server's message, `param.error`, is the Field's)
  const unparsed = draft !== null && !isHexColor(draft)
  const formatId = `${id}-format`
  const ariaDescribedBy = field.describe(unparsed ? errorTextId(formatId) : undefined)

  return (
    <ParamField field={field}>
      <div>
        <div className="flex items-center gap-1.5">
          <div className="relative size-8 shrink-0 cursor-pointer overflow-hidden rounded-lg border border-input bg-checker focus-within:ring-3 focus-within:ring-focus-ring">
            <span aria-hidden className="absolute inset-0" style={{ backgroundColor: value }} />
            <input
              type="color"
              value={toPickerValue(value)}
              onChange={(event) => {
                // Keep an existing alpha channel when picking a new colour.
                const alpha = value.length === 9 ? value.slice(7) : ""
                param.setValue(event.target.value + alpha)
              }}
              disabled={disabled}
              aria-label={label ? t("Pick a color for {{label}}", { label }) : t("Pick a color")}
              className="absolute inset-0 size-full cursor-pointer opacity-0"
            />
          </div>
          <Input
            id={id}
            value={draft ?? value}
            spellCheck={false}
            aria-label={label ? undefined : fallbackName}
            aria-describedby={ariaDescribedBy}
            aria-invalid={unparsed || Boolean(param.error)}
            onChange={(event) => {
              const next = event.target.value.trim()
              setDraft(next)
              if (isHexColor(next)) param.setValue(next.toLowerCase())
            }}
            onBlur={() => setDraft(null)}
            disabled={disabled}
            className="font-mono text-xs uppercase"
          />
        </div>
        <FieldCheck id={formatId} message={unparsed ? t("Enter a hex color, such as #ff8800.") : null} />
      </div>
    </ParamField>
  )
}
