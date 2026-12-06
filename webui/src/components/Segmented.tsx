/** Segmented control: radio-group semantics (arrow keys, one tab stop), pill styling. */
import { RadioGroup, RadioItemBase } from "@/components/ui/radio-group"
import { cn } from "@/lib/utils"

type SegmentedProps<V extends string | number> = {
  /** `hint`: the option's tooltip (also its accessible description). */
  options: readonly { value: V; label: string; hint?: string }[]
  value: V | null
  onValueChange: (value: V) => void
  disabled?: boolean
  id?: string
  "aria-labelledby"?: string
  "aria-label"?: string
  "aria-describedby"?: string
  "aria-invalid"?: boolean
  className?: string
  size?: "sm" | "default"
}

export function Segmented<V extends string | number>(props: SegmentedProps<V>) {
  const hasSelected = props.options.some((option) => option.value === props.value)
  return (
    <RadioGroup
      id={props.id}
      value={props.value}
      onValueChange={(value) => props.onValueChange(value as V)}
      disabled={props.disabled}
      aria-labelledby={props["aria-labelledby"]}
      aria-label={props["aria-label"]}
      aria-describedby={props["aria-describedby"]}
      aria-invalid={props["aria-invalid"] || undefined}
      className={cn(
        // equal columns as wide as the longest label (stretched when the group is full width), one row
        "inline-grid w-auto max-w-full auto-cols-fr grid-flow-col items-center gap-0.5 rounded-lg bg-muted p-0.5 data-disabled:opacity-60 dark:on-popover:bg-background",
        props.className,
      )}
    >
      {props.options.map((option, index) => (
        <RadioItemBase
          key={String(option.value)}
          value={option.value}
          first={!hasSelected && index === 0}
          title={option.hint}
          className={cn(
            "min-w-0 truncate rounded-[calc(var(--radius-lg)-2px)] px-2.5 text-[0.8rem] font-medium text-muted-foreground transition-colors outline-none select-none",
            "hover:text-foreground focus-visible:ring-3 focus-visible:ring-focus-ring data-disabled:pointer-events-none",
            // a tone and an inset edge, no shadow (shadows are for what floats): the tone alone is too
            // close to the track to show which segment is on (frontend.md)
            "data-checked:bg-card data-checked:text-foreground data-checked:inset-ring data-checked:inset-ring-muted-foreground dark:data-checked:bg-accent",
            props.size === "sm" ? "h-6" : "h-7",
          )}
        >
          {option.label}
        </RadioItemBase>
      ))}
    </RadioGroup>
  )
}
