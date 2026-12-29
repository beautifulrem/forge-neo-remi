import type { ComponentProps } from "react"
import { cn } from "cn"

import { useToggleState } from "./use-toggle-state"

type SwitchProps = Omit<ComponentProps<"button">, "onChange" | "type" | "role"> & {
  size?: "sm" | "default"
  checked?: boolean
  defaultChecked?: boolean
  onCheckedChange?: (checked: boolean) => void
}

function Switch({ className, size = "default", checked, defaultChecked, disabled, onCheckedChange, onClick, ...props }: SwitchProps) {
  const { isChecked, buttonProps } = useToggleState({ checked, defaultChecked, disabled, onCheckedChange, onClick })

  return (
    <button
      {...props}
      type="button"
      role="switch"
      data-slot="switch"
      data-size={size}
      {...buttonProps}
      className={cn(
        "peer group/switch relative inline-flex shrink-0 items-center rounded-[5px] border border-transparent transition-[background-color,box-shadow] outline-none group-has-[:focus-visible]/field-label:border-transparent group-has-[:focus-visible]/field-label:ring-0 after:absolute after:-inset-x-3 after:-inset-y-2 focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring aria-invalid:border-destructive aria-invalid:not-focus-visible:ring-3 aria-invalid:not-focus-visible:ring-destructive/20 data-[size=default]:h-[18.4px] data-[size=default]:w-[32px] data-[size=sm]:h-[14px] data-[size=sm]:w-[24px] dark:aria-invalid:not-focus-visible:ring-destructive/40 data-checked:bg-primary data-unchecked:bg-foreground/28 dark:data-unchecked:bg-foreground/24 data-disabled:cursor-not-allowed data-disabled:opacity-50",
        className,
      )}
    >
      <span
        data-slot="switch-thumb"
        data-checked={isChecked ? "" : undefined}
        data-unchecked={!isChecked ? "" : undefined}
        className="pointer-events-none block rounded-[3px] bg-background ring-0 transition-transform group-data-[size=default]/switch:size-4 group-data-[size=sm]/switch:size-3 group-data-[size=default]/switch:data-checked:translate-x-[calc(100%-2px)] group-data-[size=sm]/switch:data-checked:translate-x-[calc(100%-2px)] dark:data-checked:bg-primary-foreground group-data-[size=default]/switch:data-unchecked:translate-x-0 group-data-[size=sm]/switch:data-unchecked:translate-x-0 dark:data-unchecked:bg-foreground"
      />
    </button>
  )
}

export { Switch }
