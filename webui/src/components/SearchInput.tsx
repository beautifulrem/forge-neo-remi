import { Search, X } from "@/components/icons"
import type { ComponentProps, ReactNode } from "react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Kbd } from "@/components/ui/kbd"
import { cn } from "@/lib/utils"

type SearchInputProps = Omit<ComponentProps<"input">, "onChange" | "type"> & {
  value: string
  onValueChange: (value: string) => void
  type?: "search" | "text"
  /** Class for the outer relative wrapper. */
  wrapperClassName?: string
  /** Show an inline clear button when non-empty (string sets its aria-label). */
  clearLabel?: string
  /** Keyboard shortcut hint shown when empty (hidden on narrow/touch viewports). */
  shortcut?: string
  /** Extra trailing content placed before the clear button / shortcut badge. */
  endAddon?: ReactNode
  /** Clear the input on Escape when non-empty (prevents closing an enclosing dialog/drawer). */
  escapeClears?: boolean
}

/** Compact toolbar/list search input with a leading magnifying glass icon and optional trailing clear/shortcut controls. */
export function SearchInput({
  value,
  onValueChange,
  type = "search",
  wrapperClassName,
  className,
  clearLabel,
  shortcut,
  endAddon,
  escapeClears,
  onKeyDown,
  ...props
}: SearchInputProps) {
  const hasEnd = Boolean(clearLabel || shortcut || endAddon)
  return (
    <div className={cn("relative", wrapperClassName)}>
      <Search className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden />
      <Input
        type={type}
        value={value}
        onChange={(event) => onValueChange(event.target.value)}
        onKeyDown={(event) => {
          if (escapeClears && event.key === "Escape" && value) {
            event.preventDefault()
            event.stopPropagation()
            onValueChange("")
            return
          }
          onKeyDown?.(event)
        }}
        className={cn(
          "h-7 pl-7 text-xs",
          clearLabel && "[&::-webkit-search-cancel-button]:hidden",
          endAddon ? "pr-16" : hasEnd && "pr-7",
          className,
        )}
        {...props}
      />
      {hasEnd ? (
        <div className="absolute top-1/2 right-1 flex -translate-y-1/2 items-center gap-1">
          {endAddon}
          {clearLabel && value ? (
            <Button variant="ghost" size="icon-xs" aria-label={clearLabel} onClick={() => onValueChange("")}>
              <X />
            </Button>
          ) : shortcut ? (
            <Kbd className="hidden sm:inline-flex touch-only:hidden!" aria-hidden>
              {shortcut}
            </Kbd>
          ) : null}
        </div>
      ) : null}
    </div>
  )
}
