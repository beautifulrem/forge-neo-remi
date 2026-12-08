import { type ComponentProps, useId, useRef, useState } from "react"
import { cn } from "cn"
import { useTranslation } from "react-i18next"
import { ChevronDown, ChevronUpIcon } from "@/components/icons"

const clampValue = (v: number, min?: number, max?: number) => (min !== undefined && v < min ? min : max !== undefined && v > max ? max : v)
const isIncomplete = (s: string) => /^[+-]?\.?$/.test(s) || s.endsWith(".") || /[eE][+-]?$/.test(s)

function parseNumeric(text: string): number | null {
  const norm = text.trim().replace(/[\s,]/g, "")
  if (!norm || !/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(norm)) return null
  const parsed = Number(norm)
  return Number.isFinite(parsed) ? parsed : null
}

function formatNumeric(value: number | null | undefined, format?: Intl.NumberFormatOptions): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return ""
  return format ? new Intl.NumberFormat("en-US", { useGrouping: false, ...format }).format(value) : String(value)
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

const STEPPER_CLS = "grid flex-1 place-items-center text-muted-foreground transition-colors outline-none hover:bg-muted hover:text-foreground disabled:opacity-40"

/** Numeric input in the base-nova style; steppers are optional (`steppers={false}` for tight spots). */
export function NumberField({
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
    if (!focused && draft !== null && !Object.is(current, draft.emitted)) setDraft(null)
  }

  const emit = (next: number | null) => {
    if (!controlled) setUncontrolled(next)
    onValueChange?.(next)
  }

  const commit = (next: number | null, notify: boolean) => {
    setDraft(null)
    preEditRef.current = next
    if (notify) emit(next)
    else if (!controlled) setUncontrolled(next)
    onValueCommitted?.(next)
  }

  const commitText = (raw: string) => {
    const trimmed = raw.trim()
    if (!trimmed) return commit(null, current !== null)
    const parsed = parseNumeric(trimmed)
    if (parsed === null) return setDraft(null)
    const clamped = clampValue(parsed, min, max)
    commit(clamped, clamped !== current)
  }

  const stepBy = (dir: 1 | -1, delta: number) => {
    if (disabled || readOnly) return
    const base = (draft !== null ? parseNumeric(draft.text) : null) ?? current ?? (dir > 0 ? (min ?? 0) - delta : (max ?? 0) + delta)
    const clamped = clampValue(Number((base + dir * delta).toFixed(10)), min, max)
    commit(clamped, clamped !== current)
  }

  const locked = Boolean(disabled || readOnly)
  const atMax = locked || (max !== undefined && current !== null && current >= max)
  const atMin = locked || (min !== undefined && current !== null && current <= min)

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
          value={draft !== null ? draft.text : formatNumeric(current, format)}
          onFocus={() => {
            setFocused(true)
            if (draft === null) preEditRef.current = current
          }}
          onChange={(e) => {
            const raw = e.target.value
            if (draft === null) preEditRef.current = current
            const trimmed = raw.trim()
            if (!trimmed) {
              emit(null)
              return setDraft({ text: raw, emitted: null })
            }
            const parsed = isIncomplete(trimmed) ? null : parseNumeric(trimmed)
            if (parsed !== null && (min === undefined || parsed >= min) && (max === undefined || parsed <= max)) {
              emit(parsed)
              setDraft({ text: raw, emitted: parsed })
            } else setDraft({ text: raw, emitted: current })
          }}
          onBlur={() => {
            setFocused(false)
            if (draft !== null) commitText(draft.text)
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter") { if (draft !== null) commitText(draft.text); return }
            if (e.key === "Escape" && draft !== null) {
              e.stopPropagation()
              const original = preEditRef.current
              setDraft(null)
              if (current !== original) emit(original)
              return
            }
            if (e.key === "ArrowUp" || e.key === "ArrowDown") {
              e.preventDefault()
              const delta = e.altKey && smallStep !== undefined ? smallStep : e.shiftKey ? (largeStep ?? step * 10) : step
              stepBy(e.key === "ArrowUp" ? 1 : -1, delta)
            } else if (e.key === "Home" && min !== undefined && !locked) {
              e.preventDefault()
              commit(min, min !== current)
            } else if (e.key === "End" && max !== undefined && !locked) {
              e.preventDefault()
              commit(max, max !== current)
            }
          }}
          className={cn("w-full min-w-0 flex-1 bg-transparent px-2 text-sm tabular-nums outline-none placeholder:text-muted-foreground", inputClassName)}
        />
        {steppers ? (
          // touch screens type the value (numeric keyboard): 16 px steppers are too small a target
          <div className="flex w-5 shrink-0 flex-col border-l border-input pointer-coarse:hidden">
            {([
              [1, atMax, t("Increase"), ChevronUpIcon, ""],
              [-1, atMin, t("Decrease"), ChevronDown, "border-t border-input"],
            ] as const).map(([dir, off, label, Icon, border]) => (
              <button
                key={dir}
                type="button"
                tabIndex={-1}
                aria-label={label}
                aria-controls={inputId}
                disabled={off}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => stepBy(dir, step)}
                className={cn(STEPPER_CLS, border)}
              >
                <Icon className="size-3" />
              </button>
            ))}
          </div>
        ) : null}
      </div>
    </div>
  )
}
