import type { ComponentProps, ReactNode } from "react"
import { Button } from "@/components/ui/button"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"

type ButtonProps = ComponentProps<typeof Button>

type TooltipButtonProps = {
  label: string
  /** Optional custom tooltip content (defaults to `label`). */
  tooltip?: ReactNode
  /** Optional `aria-keyshortcuts` value. */
  shortcut?: string
  variant?: ButtonProps["variant"]
  size?: ButtonProps["size"]
  pressed?: boolean
  disabled?: boolean
  onClick?: ButtonProps["onClick"]
  /** Fires on pointer enter / focus (e.g. to preload a lazy dialog). */
  onIntent?: () => void
  className?: string
  children: ReactNode
}

/** Icon button with a matching Tooltip and `aria-label`. */
export function TooltipButton({
  label,
  tooltip,
  shortcut,
  variant = "ghost",
  size = "icon-sm",
  pressed,
  disabled,
  onClick,
  onIntent,
  className,
  children,
}: TooltipButtonProps) {
  return (
    <Tooltip>
      <TooltipTrigger
        render={
          <Button
            variant={variant}
            size={size}
            aria-label={label}
            aria-pressed={pressed}
            aria-keyshortcuts={shortcut}
            disabled={disabled}
            onClick={onClick}
            onPointerEnter={onIntent}
            onFocus={onIntent}
            className={className}
          />
        }
      >
        {children}
      </TooltipTrigger>
      <TooltipContent>{tooltip ?? label}</TooltipContent>
    </Tooltip>
  )
}
