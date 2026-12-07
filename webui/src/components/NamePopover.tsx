import { type ReactElement, useRef } from "react"
import { useTranslation } from "react-i18next"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"

type NamePopoverProps = {
  open: boolean
  onOpenChange: (open: boolean) => void
  trigger: ReactElement
  /** Popover accessible name. */
  ariaLabel: string
  /** Visible `<label>` above the input (when omitted, `ariaLabel` or `inputLabel` names the input). */
  fieldLabel?: string
  inputLabel?: string
  placeholder: string
  value: string
  onValueChange: (value: string) => void
  submitLabel: string
  submitDisabled?: boolean
  onSubmit: () => void
  align?: "start" | "center" | "end"
  inputClassName?: string
}

/** Single-field name prompt in a popover with Cancel / Submit actions and safe `initialFocus`. */
export function NamePopover({
  open,
  onOpenChange,
  trigger,
  ariaLabel,
  fieldLabel,
  inputLabel,
  placeholder,
  value,
  onValueChange,
  submitLabel,
  submitDisabled,
  onSubmit,
  align = "start",
  inputClassName = "h-7 text-xs",
}: NamePopoverProps) {
  const { t } = useTranslation()
  const inputRef = useRef<HTMLInputElement>(null)
  const input = (
    <Input
      ref={inputRef}
      value={value}
      onChange={(event) => onValueChange(event.target.value)}
      placeholder={placeholder}
      aria-label={fieldLabel ? undefined : (inputLabel ?? placeholder)}
      className={inputClassName}
    />
  )
  return (
    <Popover open={open} onOpenChange={onOpenChange}>
      <PopoverTrigger render={trigger} />
      <PopoverContent aria-label={ariaLabel} align={align} className="w-64 p-3" initialFocus={inputRef}>
        <form
          className="flex flex-col gap-2"
          onSubmit={(event) => {
            event.preventDefault()
            onSubmit()
          }}
        >
          {fieldLabel ? (
            <label className="flex flex-col gap-1 text-xs font-medium">
              {fieldLabel}
              {input}
            </label>
          ) : (
            input
          )}
          <div className="flex justify-end gap-1.5">
            <Button type="button" variant="ghost" size="sm" className="h-7" onClick={() => onOpenChange(false)}>
              {t("Cancel")}
            </Button>
            <Button type="submit" size="sm" className="h-7" disabled={submitDisabled}>
              {submitLabel}
            </Button>
          </div>
        </form>
      </PopoverContent>
    </Popover>
  )
}
