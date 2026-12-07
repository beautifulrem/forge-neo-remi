/** Shared chrome for inputs: label (with its hint tooltip), modified dot (click = reset), trailing slot, info text. */
import { CircleAlert, RotateCcw } from "@/components/icons"
import { type ReactElement, type ReactNode, use } from "react"
import { useTranslation } from "react-i18next"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { cn } from "@/lib/utils"
import { errorTextId, hintTextId, infoTextId, labelId as labelIdOf } from "./a11y"
import { type FieldParam, InactiveContext } from "./hooks"

/** Dotted underline: the label has a tooltip. */
export const HINTED = "cursor-help underline decoration-muted-foreground/50 decoration-dotted underline-offset-[3px]"

/**
 * A field label with the param's `hint` (A1111's tooltips): shown on hover
 * of the label, and given to assistive technology as the hidden text
 * `hintTextId(id)` the control lists in its aria-describedby (`hintRef`).
 * `hint` is untranslated; without one the label renders as is.
 */
export function HintedLabel({ id, hint, label }: { id: string; hint?: string | null; label: ReactElement }) {
  const { t } = useTranslation()
  if (!hint) return label
  const text = t(hint)
  return (
    <>
      <Tooltip>
        <TooltipTrigger render={label} />
        <TooltipContent className="max-w-sm">{text}</TooltipContent>
      </Tooltip>
      <span id={hintTextId(id)} className="sr-only">
        {text}
      </span>
    </>
  )
}

function formatDefault(value: unknown): string {
  if (value === null || value === undefined || value === "") return "—"
  if (typeof value === "string") return value.length > 40 ? `${value.slice(0, 40)}…` : value
  const text = JSON.stringify(value)
  return text.length > 40 ? `${text.slice(0, 40)}…` : text
}

export function ModifiedDot(props: { onReset: () => void; defaultValue?: unknown; label?: string; disabled?: boolean }) {
  const { t } = useTranslation()
  const what = props.label ? t("Reset {{label}} to default", { label: props.label }) : t("Reset to default")
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <button
            type="button"
            aria-label={what}
            disabled={props.disabled}
            onClick={props.onReset}
            // a 32 px target (`after:`) that reaches no neighbour: 4 px of margin each side make the room
            // between the label and the row's controls; 8 px below is the field's gap to its control
            className="group/dot relative mx-1 grid size-4 shrink-0 place-items-center rounded-full outline-none after:absolute after:-inset-2 after:rounded-full focus-visible:ring-3 focus-visible:ring-focus-ring disabled:pointer-events-none"
          />
        }
      >
        <span aria-hidden className="size-1.5 rounded-full bg-primary transition-opacity group-hover/dot:opacity-0 group-focus-visible/dot:opacity-0" />
        <RotateCcw
          aria-hidden
          className="absolute size-3 text-primary opacity-0 transition-opacity group-hover/dot:opacity-100 group-focus-visible/dot:opacity-100"
        />
      </TooltipTrigger>
      <TooltipContent>
        {what}
        {"defaultValue" in props ? <span className="text-muted-foreground/80"> · {formatDefault(props.defaultValue)}</span> : null}
      </TooltipContent>
    </Tooltip>
  )
}

type FieldProps = {
  id: string
  /** Already translated; empty hides the label row (unless `trailing`). */
  label: string
  info?: string | null
  /** Untranslated tooltip of the label; the control lists `hintRef(id, hint)` in its aria-describedby. */
  hint?: string | null
  /** Server validation message; the control must reference it (`describedBy`) and set aria-invalid. */
  error?: string | null
  modified?: boolean
  defaultValue?: unknown
  onReset?: () => void
  disabled?: boolean
  /** Rendered at the right end of the label row (e.g. a slider's number box). */
  trailing?: ReactNode
  /** `label` points at the control via htmlFor (false for groups: uses aria-labelledby). */
  labelFor?: boolean
  className?: string
  children: ReactNode
}

export function Field(props: FieldProps) {
  const { t } = useTranslation()
  const showHeader = props.label !== "" || props.trailing !== undefined || props.modified
  const labelId = labelIdOf(props.id)
  const infoId = infoTextId(props.id)
  // `inactive_if`: the value has no effect now; dimmed (clear again while pointed at or focused), still editable
  const inactive = use(InactiveContext) && !props.disabled
  return (
    <div
      className={cn(
        "group/field flex min-w-0 flex-col gap-1.5",
        props.disabled && "opacity-60",
        inactive && "opacity-50 transition-opacity focus-within:opacity-100 hover:opacity-100",
        props.className,
      )}
      data-disabled={props.disabled || undefined}
      data-inactive={inactive || undefined}
      data-invalid={props.error ? true : undefined}
    >
      {showHeader ? (
        <div className="flex min-h-5 items-center gap-1">
          {props.label ? (
            <HintedLabel
              id={props.id}
              hint={props.hint}
              label={
                <label
                  id={labelId}
                  htmlFor={props.labelFor === false ? undefined : props.id}
                  title={props.hint ? undefined : props.label}
                  // wraps (two lines at most) rather than hiding the end of long or translated labels; CJK
                  // text breaks between words (at spaces), never leaving one character on a line of its
                  // own, unless a word alone is wider than the room (break-words)
                  className={cn(
                    "line-clamp-2 min-w-0 text-[0.8rem] leading-5 font-medium break-words break-keep text-pretty hyphens-auto text-foreground/85 select-none",
                    props.hint && HINTED,
                  )}
                >
                  {props.label}
                </label>
              }
            />
          ) : null}
          {props.modified && props.onReset ? (
            <ModifiedDot onReset={props.onReset} defaultValue={props.defaultValue} label={props.label} disabled={props.disabled} />
          ) : null}
          {/* -my-1: a trailing control up to h-7 (a slider's number box) does not make this row taller, so the labels
              of fields side by side in a row line up whatever control each has */}
          {props.trailing ? <div className="-my-1 ml-auto flex shrink-0 items-center">{props.trailing}</div> : null}
        </div>
      ) : null}
      {inactive ? <p className="sr-only">{t("Not used with the current values")}</p> : null}
      {props.children}
      {props.info ? (
        <p id={infoId} className="text-xs leading-snug text-muted-foreground">
          {t(props.info)}
        </p>
      ) : null}
      {props.error ? <FieldError id={props.id} message={props.error} /> : null}
    </div>
  )
}

/**
 * A field's own check of the text typed into it (a size, a hex color): what it takes, under the
 * field while the text does not parse, so an invalid field says why in text and not with its red
 * edge alone. It is written into a polite live region that stays mounted, so a screen reader reads
 * it as it appears (a region added with its text already in it is often not read); the control
 * lists `errorTextId(id)` in its aria-describedby while invalid. Empty, the region takes no room:
 * the message brings the field's 6 px gap above it, so put it where nothing spaces it (`gap-*`).
 */
export function FieldCheck({ id, message }: { id: string; message: string | null }) {
  return <div aria-live="polite">{message ? <FieldError id={id} message={message} className="mt-1.5" /> : null}</div>
}

/** A server validation message under a control, already in the UI language (`fieldErrorText`). */
export function FieldError({ id, message, className }: { id: string; message: string; className?: string }) {
  return (
    <p id={errorTextId(id)} className={cn("flex items-start gap-1 text-xs leading-snug font-medium text-destructive", className)}>
      <CircleAlert aria-hidden className="mt-px size-3.5 shrink-0" />
      <span className="min-w-0 break-words">{message}</span>
    </p>
  )
}

/** `<Field>` pre-wired from `useFieldParam` so inputs only specify layout-specific props. */
export function ParamField<T>({
  field,
  onReset,
  trailing,
  labelFor,
  className,
  children,
}: {
  field: Pick<FieldParam<T>, "id" | "param" | "label" | "disabled">
  onReset?: () => void
  trailing?: ReactNode
  labelFor?: boolean
  className?: string
  children: ReactNode
}) {
  const { id, param, label, disabled } = field
  return (
    <Field
      id={id}
      label={label}
      info={param.info}
      hint={param.hint}
      error={param.error}
      modified={param.modified}
      defaultValue={param.defaultValue}
      onReset={onReset ?? param.reset}
      disabled={disabled}
      trailing={trailing}
      labelFor={labelFor}
      className={className}
    >
      {children}
    </Field>
  )
}
