import { Search } from "@/components/icons"
import type { ComponentProps } from "react"
import { Input } from "@/components/ui/input"
import { cn } from "@/lib/utils"

type SearchInputProps = Omit<ComponentProps<"input">, "onChange" | "type"> & {
  value: string
  onValueChange: (value: string) => void
  type?: "search" | "text"
  /** Class for the outer relative wrapper. */
  wrapperClassName?: string
}

/** Compact toolbar/list search input with a leading magnifying glass icon. */
export function SearchInput({ value, onValueChange, type = "search", wrapperClassName, className, ...props }: SearchInputProps) {
  return (
    <div className={cn("relative", wrapperClassName)}>
      <Search className="pointer-events-none absolute top-1/2 left-2 size-3.5 -translate-y-1/2 text-muted-foreground" aria-hidden />
      <Input
        type={type}
        value={value}
        onChange={(event) => onValueChange(event.target.value)}
        className={cn("h-7 pl-7 text-xs", className)}
        {...props}
      />
    </div>
  )
}
