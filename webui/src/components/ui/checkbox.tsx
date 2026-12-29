import type { ComponentProps } from "react"
import { cn } from "cn"

import { Check } from "@/components/icons"
import { useToggleState } from "./use-toggle-state"

type CheckboxProps = Omit<ComponentProps<"button">, "onChange" | "type" | "role"> & {
  checked?: boolean
  defaultChecked?: boolean
  onCheckedChange?: (checked: boolean) => void
}

function Checkbox({ className, checked, defaultChecked, disabled, onCheckedChange, onClick, onKeyDown, ...props }: CheckboxProps) {
  const { isChecked, buttonProps } = useToggleState({ checked, defaultChecked, disabled, onCheckedChange, onClick })

  return (
    <button
      {...props}
      type="button"
      role="checkbox"
      data-slot="checkbox"
      {...buttonProps}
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
    >
      <span data-slot="checkbox-indicator" className="grid place-content-center text-current transition-none [&>svg]:size-3.5">
        {isChecked ? <Check /> : null}
      </span>
    </button>
  )
}

export { Checkbox }
