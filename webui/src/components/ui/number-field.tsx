import { type ComponentProps, useId, useRef, useState } from "react"
import { cn } from "cn"
import { ChevronDownIcon, ChevronUpIcon } from "@/components/icons"
import { useTranslation } from "react-i18next"

function clampValue(value: number, min?: number, max?: number): number {
  let out = value
  if (min !== undefined && out < min) out = min
  if (max !== undefined && out > max) out = max
  return out
}

function isIncompleteNumber(text: string): boolean {
  return text === "-" || text === "+" || text === "." || text === "-." || text === "+." || text.endsWith(".") || /[eE][+-]?$/.test(text)
}

function parseNumeric(text: string): number | null {
  const trimmed = text.trim()
  if (!trimmed) return null
  const normalized = trimmed.replace(/[\s,]/g, "")
  if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(normalized)) return null
  const parsed = Number(normalized)
  return Number.isFinite(parsed) ? parsed : null
}

function formatNumeric(value: number | null | undefined, format?: Intl.NumberFormatOptions): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return ""
  if (format) {
    return new Intl.NumberFormat("en-US", { useGrouping: false, ...format }).format(value)
  }
  return String(value)
}

type NumberFieldProps = Omit<ComponentProps<"div">, "defaultValue" | "onChange"> & {
  id?: string
  name?: string
  value?: number | null
  defaultValue?: number | null
  min?: number
  max?: number
  step?: number
  smallStep?: number
  largeStep?: number
  format?: Intl.NumberFormatOptions
  disabled?: boolean
  readOnly?: boolean
  required?: boolean
  placeholder?: string
  onValueChange?: (value: number | null) => void
  onValueCommitted?: (value: number | null) => void
  inputClassName?: string
  steppers?: boolean
  size?: "sm" | "default"
  "aria-label"?: string
  "aria-labelledby"?: string
  "aria-describedby"?: string
  "aria-invalid"?: boolean
}

/** Numeric input in the base-nova style; steppers are optional (`steppers={false}` for tight spots). */
function NumberField({
  className,
  inputClassName,
  steppers = true,
  size = "default",
  id,
  name,
  value,
  defaultValue,
  min,
  max,
  step = 1,
  smallStep,
  largeStep,
  format,
  disabled,
  readOnly,
  required,
  placeholder,
  onValueChange,
  onValueCommitted,
  "aria-label": ariaLabel,
  "aria-labelledby": ariaLabelledBy,
  "aria-describedby": ariaDescribedBy,
  "aria-invalid": ariaInvalid,
  ...props
}: NumberFieldProps) {
  const { t } = useTranslation()
  const fallbackId = useId()
  const inputId = id ?? fallbackId
  const controlled = value !== undefined
  const [uncontrolled, setUncontrolled] = useState<number | null>(defaultValue ?? null)
  const current = controlled ? value : uncontrolled
  const [draft, setDraft] = useState<{ text: string; emitted: number | null } | null>(null)
  const [focused, setFocused] = useState(false)
  const [prevValue, setPrevValue] = useState<number | null>(current)
  const preEditRef = useRef<number | null>(current)

  if (!Object.is(current, prevValue)) {
    setPrevValue(current)
    if (!focused && draft !== null && !Object.is(current, draft.emitted)) {
      setDraft(null)
    }
  }

  const display = draft !== null ? draft.text : formatNumeric(current, format)

  const commit = (next: number | null, notifyChange: boolean) => {
    setDraft(null)
    preEditRef.current = next
    if (!controlled) setUncontrolled(next)
    if (notifyChange) onValueChange?.(next)
    onValueCommitted?.(next)
  }

  const commitText = (raw: string) => {
    const trimmed = raw.trim()
    if (trimmed === "") {
      commit(null, current !== null)
      return
    }
    const parsed = parseNumeric(trimmed)
    if (parsed === null) {
      setDraft(null)
      return
    }
    const clamped = clampValue(parsed, min, max)
    commit(clamped, clamped !== current)
  }

  const stepBy = (direction: 1 | -1, delta: number) => {
    if (disabled || readOnly) return
    const parsedDraft = draft !== null ? parseNumeric(draft.text) : null
    const base = parsedDraft ?? current ?? (direction > 0 ? (min ?? 0) - delta : (max ?? 0) + delta)
    const raw = Number((base + direction * delta).toFixed(10))
    const clamped = clampValue(raw, min, max)
    commit(clamped, clamped !== current)
  }

  const atMax = disabled || readOnly || (max !== undefined && current !== null && current >= max)
  const atMin = disabled || readOnly || (min !== undefined && current !== null && current <= min)

  return (
    <div data-slot="number-field" className={cn("min-w-0", className)} {...props}>
      <div
        data-size={size}
        data-invalid={ariaInvalid || undefined}
        data-disabled={disabled || undefined}
        className="flex w-full items-stretch overflow-hidden rounded-sm border border-transparent bg-field transition-colors focus-within:border-ring focus-within:ring-3 focus-within:ring-focus-ring data-disabled:cursor-not-allowed data-disabled:opacity-50 data-invalid:border-destructive data-invalid:not-focus-within:ring-3 data-invalid:not-focus-within:ring-destructive/20 data-[size=default]:h-8 data-[size=sm]:h-7"
      >
        <input
          id={inputId}
          name={name}
          type="text"
          inputMode="decimal"
          autoComplete="off"
          spellCheck={false}
          disabled={disabled}
          readOnly={readOnly}
          required={required}
          placeholder={placeholder}
          aria-label={ariaLabel}
          aria-labelledby={ariaLabelledBy}
          aria-describedby={ariaDescribedBy}
          aria-invalid={ariaInvalid || undefined}
          value={display}
          onFocus={() => {
            setFocused(true)
            if (draft === null) preEditRef.current = current
          }}
          onChange={(event) => {
            const raw = event.target.value
            if (draft === null) preEditRef.current = current
            const trimmed = raw.trim()
            if (trimmed === "") {
              if (!controlled) setUncontrolled(null)
              onValueChange?.(null)
              setDraft({ text: raw, emitted: null })
              return
            }
            if (isIncompleteNumber(trimmed)) {
              setDraft({ text: raw, emitted: current })
              return
            }
            const parsed = parseNumeric(trimmed)
            if (parsed !== null && (min === undefined || parsed >= min) && (max === undefined || parsed <= max)) {
              if (!controlled) setUncontrolled(parsed)
              onValueChange?.(parsed)
              setDraft({ text: raw, emitted: parsed })
            } else {
              setDraft({ text: raw, emitted: current })
            }
          }}
          onBlur={() => {
            setFocused(false)
            if (draft !== null) commitText(draft.text)
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter") {
              if (draft !== null) commitText(draft.text)
              return
            }
            if (event.key === "Escape" && draft !== null) {
              const original = preEditRef.current
              setDraft(null)
              if (current !== original) {
                if (!controlled) setUncontrolled(original)
                onValueChange?.(original)
              }
              return
            }
            if (event.key === "ArrowUp" || event.key === "ArrowDown") {
              event.preventDefault()
              const delta = event.altKey && smallStep !== undefined ? smallStep : event.shiftKey ? (largeStep ?? step * 10) : step
              stepBy(event.key === "ArrowUp" ? 1 : -1, delta)
              return
            }
            if (event.key === "Home" && min !== undefined && !disabled && !readOnly) {
              event.preventDefault()
              commit(min, min !== current)
              return
            }
            if (event.key === "End" && max !== undefined && !disabled && !readOnly) {
              event.preventDefault()
              commit(max, max !== current)
            }
          }}
          className={cn(
            "w-full min-w-0 flex-1 bg-transparent px-2 text-sm tabular-nums outline-none placeholder:text-muted-foreground",
            inputClassName,
          )}
        />
        {steppers ? (
          // touch screens type the value (numeric keyboard): 16 px steppers are too small a target
          <div className="flex w-5 shrink-0 flex-col border-l border-input pointer-coarse:hidden">
            <button
              type="button"
              tabIndex={-1}
              aria-label={t("Increase")}
              aria-controls={inputId}
              disabled={atMax}
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => stepBy(1, step)}
              className="grid flex-1 place-items-center text-muted-foreground transition-[color,background-color,box-shadow] outline-none hover:bg-muted hover:text-foreground disabled:opacity-40"
            >
              <ChevronUpIcon className="size-3" />
            </button>
            <button
              type="button"
              tabIndex={-1}
              aria-label={t("Decrease")}
              aria-controls={inputId}
              disabled={atMin}
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => stepBy(-1, step)}
              className="grid flex-1 place-items-center border-t border-input text-muted-foreground transition-colors outline-none hover:bg-muted hover:text-foreground disabled:opacity-40"
            >
              <ChevronDownIcon className="size-3" />
            </button>
          </div>
        ) : null}
      </div>
    </div>
  )
}

export { NumberField }
