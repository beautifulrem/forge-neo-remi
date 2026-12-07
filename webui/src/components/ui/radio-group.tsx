/** Native ARIA radio group primitive (roving tabindex, arrow/Home/End navigation, RTL-aware). */
import * as React from "react"
import { cn } from "cn"

type RadioValue = string | number | null | undefined

type RadioGroupContextValue = {
  value: RadioValue
  disabled?: boolean
  fallbackValue: RadioValue
  select: (value: RadioValue) => void
  register: (value: RadioValue, el: HTMLButtonElement | null) => void
  onKeyDown: (value: RadioValue, event: React.KeyboardEvent<HTMLButtonElement>) => void
}

const RadioGroupContext = React.createContext<RadioGroupContextValue | null>(null)

function mergeRefs<T>(...refs: (React.Ref<T> | undefined)[]) {
  return (node: T | null) => {
    for (const ref of refs) {
      if (typeof ref === "function") ref(node)
      else if (ref && "current" in ref) ref.current = node
    }
  }
}

export type RadioGroupProps = Omit<React.ComponentProps<"div">, "onChange"> & {
  value?: RadioValue
  onValueChange?: (value: unknown) => void
  disabled?: boolean
}

function RadioGroup({ value, onValueChange, disabled, className, children, ref, ...props }: RadioGroupProps) {
  const groupRef = React.useRef<HTMLDivElement | null>(null)
  const valueByElRef = React.useRef(new WeakMap<HTMLButtonElement, RadioValue>())
  const [fallbackValue, setFallbackValue] = React.useState<RadioValue>(null)

  const register = (itemValue: RadioValue, el: HTMLButtonElement | null) => {
    if (el) valueByElRef.current.set(el, itemValue)
  }

  React.useLayoutEffect(() => {
    const group = groupRef.current
    if (!group) return
    const radios = Array.from(group.querySelectorAll<HTMLButtonElement>('[role="radio"]:not(:disabled)'))
    const hasMatch = radios.some((el) => valueByElRef.current.get(el) === value)
    const nextFallback = hasMatch ? null : (radios[0] ? (valueByElRef.current.get(radios[0]) ?? null) : null)
    setFallbackValue((prev) => (prev === nextFallback ? prev : nextFallback))
  }, [value, disabled, children])

  const select = (next: RadioValue) => {
    if (disabled || next === value) return
    onValueChange?.(next)
  }

  const onKeyDown = (currentValue: RadioValue, event: React.KeyboardEvent<HTMLButtonElement>) => {
    if (disabled) return
    const group = groupRef.current
    if (!group) return
    const items = Array.from(group.querySelectorAll<HTMLButtonElement>('[role="radio"]:not(:disabled)')).map((el) => ({
      el,
      value: valueByElRef.current.get(el),
    }))
    const index = items.findIndex((item) => item.value === currentValue)
    if (index < 0 || items.length === 0) return
    const rtl = typeof document !== "undefined" && document.documentElement.dir === "rtl"
    let next: number | null = null
    if (event.key === "ArrowRight") next = (index + (rtl ? -1 : 1) + items.length) % items.length
    else if (event.key === "ArrowLeft") next = (index + (rtl ? 1 : -1) + items.length) % items.length
    else if (event.key === "ArrowDown") next = (index + 1) % items.length
    else if (event.key === "ArrowUp") next = (index - 1 + items.length) % items.length
    else if (event.key === "Home") next = 0
    else if (event.key === "End") next = items.length - 1
    if (next === null) return
    event.preventDefault()
    const target = items[next]!
    target.el.focus()
    select(target.value)
  }

  return (
    <RadioGroupContext.Provider value={{ value, disabled, fallbackValue, select, register, onKeyDown }}>
      <div
        ref={mergeRefs(groupRef, ref)}
        role="radiogroup"
        data-slot="radio-group"
        data-disabled={disabled ? "" : undefined}
        aria-disabled={disabled || undefined}
        className={cn("grid w-full gap-2", className)}
        {...props}
      >
        {children}
      </div>
    </RadioGroupContext.Provider>
  )
}

export type RadioItemProps = Omit<React.ComponentProps<"button">, "value" | "type"> & {
  value: string | number
  /** True when the item is first in the group (fallback tab stop when no value matches). */
  first?: boolean
}

function RadioItemBase({ value, first, disabled: itemDisabled, onClick, onKeyDown, ref, ...props }: RadioItemProps) {
  const ctx = React.useContext(RadioGroupContext)
  const disabled = Boolean(ctx?.disabled || itemDisabled)
  const checked = ctx?.value === value
  const tabbable = checked || Boolean(first) || (ctx?.fallbackValue != null && ctx.fallbackValue === value)
  return (
    <button
      {...props}
      ref={mergeRefs((el) => ctx?.register(value, el), ref)}
      type="button"
      role="radio"
      aria-checked={checked}
      data-checked={checked ? "" : undefined}
      data-disabled={disabled ? "" : undefined}
      disabled={disabled}
      tabIndex={tabbable ? 0 : -1}
      onClick={(event) => {
        onClick?.(event)
        if (!event.defaultPrevented && !disabled) ctx?.select(value)
      }}
      onKeyDown={(event) => {
        onKeyDown?.(event)
        if (!event.defaultPrevented) ctx?.onKeyDown(value, event)
      }}
    />
  )
}

function RadioGroupItem({ className, value, ...props }: RadioItemProps) {
  const ctx = React.useContext(RadioGroupContext)
  const checked = ctx?.value === value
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
      {checked ? (
        <span data-slot="radio-group-indicator" className="flex size-4 items-center justify-center">
          <span className="absolute top-1/2 left-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary-foreground" />
        </span>
      ) : null}
    </RadioItemBase>
  )
}

export { RadioGroup, RadioGroupItem, RadioItemBase }
