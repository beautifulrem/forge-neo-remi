import { Switch } from "@/components/ui/switch"
import { cn } from "@/lib/utils"
import { FieldError, HINTED, HintedLabel, ModifiedDot } from "../Field"
import { useFieldParam } from "../hooks"
import type { ToggleNode } from "../schema"

/**
 * Switch with an inline label. Conflict locks (`exclusive` groups and the
 * schema's `conflict_params`) run from `useParam`, like for every input.
 */
export function Toggle({ node }: { node: ToggleNode }) {
  const { id, param, label, fallbackName, disabled, describedBy, t } = useFieldParam<boolean>(node)
  const info = param.info

  return (
    <div className={cn("flex min-w-0 flex-col gap-1", disabled && "opacity-60")} data-invalid={param.error ? true : undefined}>
      <div className="flex min-h-7 items-center gap-2.5">
        <Switch
          id={id}
          checked={Boolean(param.value)}
          onCheckedChange={param.setValue}
          disabled={disabled}
          aria-describedby={describedBy}
          aria-invalid={param.error ? true : undefined}
          aria-label={label ? undefined : fallbackName}
        />
        {label ? (
          <HintedLabel
            id={id}
            hint={param.hint}
            label={
              <label
                htmlFor={id}
                title={param.hint ? undefined : label}
                className={cn("line-clamp-2 min-w-0 text-sm leading-5 break-words hyphens-auto select-none", param.hint && HINTED)}
              >
                {label}
              </label>
            }
          />
        ) : null}
        {param.modified ? <ModifiedDot onReset={param.reset} defaultValue={param.defaultValue} label={label} /> : null}
      </div>
      {info ? (
        <p id={`${id}-info`} className="pl-11 text-xs leading-snug text-muted-foreground">
          {t(info)}
        </p>
      ) : null}
      {param.error ? <FieldError id={id} message={param.error} className="pl-11" /> : null}
    </div>
  )
}
