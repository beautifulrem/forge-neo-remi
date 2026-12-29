import { type MouseEventHandler, useState } from "react"

export type ToggleStateOptions = {
  checked?: boolean
  defaultChecked?: boolean
  disabled?: boolean
  onCheckedChange?: (checked: boolean) => void
  onClick?: MouseEventHandler<HTMLButtonElement>
}

type ToggleButtonProps = {
  "aria-checked": boolean
  "aria-disabled": "true" | undefined
  disabled: boolean | undefined
  "data-checked": "" | undefined
  "data-unchecked": "" | undefined
  "data-disabled": "" | undefined
  onClick: MouseEventHandler<HTMLButtonElement>
}

export function useToggleState({
  checked,
  defaultChecked = false,
  disabled,
  onCheckedChange,
  onClick,
}: ToggleStateOptions): { isChecked: boolean; buttonProps: ToggleButtonProps } {
  const controlled = checked !== undefined
  const [uncontrolled, setUncontrolled] = useState(defaultChecked)
  const isChecked = controlled ? checked : uncontrolled

  return {
    isChecked,
    buttonProps: {
      "aria-checked": isChecked,
      "aria-disabled": disabled ? "true" : undefined,
      disabled,
      "data-checked": isChecked ? "" : undefined,
      "data-unchecked": !isChecked ? "" : undefined,
      "data-disabled": disabled ? "" : undefined,
      onClick: (event) => {
        onClick?.(event)
        if (event.defaultPrevented || disabled) return
        const next = !isChecked
        if (!controlled) setUncontrolled(next)
        onCheckedChange?.(next)
      },
    },
  }
}
