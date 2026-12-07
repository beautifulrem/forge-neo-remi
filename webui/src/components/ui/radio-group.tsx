/** Radio group primitives built on Base UI RadioGroup and Radio. */
import * as React from "react"
import { Radio } from "@base-ui/react/radio"
import { RadioGroup as RadioGroupPrimitive } from "@base-ui/react/radio-group"
import { cn } from "cn"

type RadioValue = string | number | null | undefined

export type RadioGroupProps = Omit<React.ComponentProps<typeof RadioGroupPrimitive>, "value" | "onValueChange"> & {
  value?: RadioValue
  onValueChange?: (value: unknown) => void
}

function RadioGroup({ value, onValueChange, className, ...props }: RadioGroupProps) {
  return (
    <RadioGroupPrimitive
      data-slot="radio-group"
      value={value}
      onValueChange={(next) => onValueChange?.(next)}
      className={cn("grid w-full gap-2", className)}
      {...props}
    />
  )
}

export type RadioItemProps = Omit<React.ComponentProps<"button">, "value" | "type"> & {
  value: string | number
  /** Accepted for compatibility; Base UI RadioGroup manages roving tabindex automatically. */
  first?: boolean
}

function RadioItemBase({ value, first: _first, className, disabled, children, ...props }: RadioItemProps) {
  return (
    <Radio.Root
      value={value}
      disabled={disabled}
      nativeButton
      render={<button type="button" {...props} />}
      className={className}
    >
      {children}
    </Radio.Root>
  )
}

function RadioGroupItem({ className, value, ...props }: RadioItemProps) {
  return (
    <RadioItemBase
      value={value}
      data-slot="radio-group-item"
      className={cn(
        "group/radio-group-item peer relative flex aspect-square size-4 shrink-0 rounded-full border border-input outline-none group-has-[:focus-visible]/field-label:ring-0 group-has-[:focus-visible]/field-label:not-data-checked:border-input after:absolute after:-inset-x-3 after:-inset-y-2 focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-focus-ring disabled:cursor-not-allowed disabled:opacity-50 aria-invalid:border-destructive aria-invalid:not-focus-visible:ring-3 aria-invalid:not-focus-visible:ring-destructive/20 aria-invalid:aria-checked:border-primary dark:bg-input/30 dark:aria-invalid:not-focus-visible:ring-destructive/40 data-checked:border-primary data-checked:bg-primary data-checked:text-primary-foreground group-has-[:focus-visible]/field-label:data-checked:border-primary dark:data-checked:bg-primary",
        className,
      )}
      {...props}
    >
      <Radio.Indicator data-slot="radio-group-indicator" className="flex size-4 items-center justify-center">
        <span className="absolute top-1/2 left-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary-foreground" />
      </Radio.Indicator>
    </RadioItemBase>
  )
}

export { RadioGroup, RadioGroupItem, RadioItemBase }
