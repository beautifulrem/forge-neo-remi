"use client"

import { type ComponentProps, useState } from "react"
import { cn } from "cn"

import { CheckIcon } from "@/components/icons"

type CheckboxProps = Omit<ComponentProps<"button">, "onChange" | "type" | "role"> & {
  checked?: boolean
  defaultChecked?: boolean
  onCheckedChange?: (checked: boolean) => void
}

function Checkbox({ className, checked, defaultChecked = false, disabled, onCheckedChange, onClick, onKeyDown, ...props }: CheckboxProps) {
  const controlled = checked !== undefined
  const [uncontrolled, setUncontrolled] = useState(defaultChecked)
  const isChecked = controlled ? checked : uncontrolled

  return (
    <button
      type="button"
      role="checkbox"
      aria-checked={isChecked}
      aria-disabled={disabled ? "true" : undefined}
      disabled={disabled}
      data-slot="checkbox"
      data-checked={isChecked ? "" : undefined}
      data-unchecked={!isChecked ? "" : undefined}
      data-disabled={disabled ? "" : undefined}
      onClick={(event) => {
        onClick?.(event)
        if (event.defaultPrevented || disabled) return
        const next = !isChecked
        if (!controlled) setUncontrolled(next)
        onCheckedChange?.(next)
      }}
      onKeyDown={(event) => {
        onKeyDown?.(event)
        if (!event.defaultPrevented && event.key === "Enter") {
          event.preventDefault()
        }
      }}
      className={cn(
        "peer relative flex size-4 shrink-0 items-center justify-center rounded-[4px] border border-input transition-colors outline-none group-has-disabled/field:opacity-50 group-has-[:focus-visible]/field-label:ring-0 group-has-[:focus-visible]/field-label:not-data-checked:border-input after:absolute after:-inset-x-3 after:-inset-y-2 focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring disabled:cursor-not-allowed disabled:opacity-50 aria-invalid:border-destructive aria-invalid:not-focus-visible:ring-3 aria-invalid:not-focus-visible:ring-destructive/20 aria-invalid:aria-checked:border-primary dark:bg-input/30 dark:aria-invalid:not-focus-visible:ring-destructive/40 data-checked:border-primary data-checked:bg-primary data-checked:text-primary-foreground group-has-[:focus-visible]/field-label:data-checked:border-primary dark:data-checked:bg-primary",
        className,
      )}
      {...props}
    >
      <span data-slot="checkbox-indicator" className="grid place-content-center text-current transition-none [&>svg]:size-3.5">
        {isChecked ? <CheckIcon /> : null}
      </span>
    </button>
  )
}

export { Checkbox }
