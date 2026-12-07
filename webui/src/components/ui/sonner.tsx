import { useTheme } from "@/lib/theme"
import { Toaster as Sonner, type ToasterProps } from "sonner"

import { CircleCheck, Info, Loader2, OctagonXIcon, TriangleAlert } from "@/components/icons"

/** `closeButtonAriaLabel`: the close buttons' label (sonner sets it per toast). */
const Toaster = ({ closeButtonAriaLabel, ...props }: ToasterProps & { closeButtonAriaLabel?: string }) => {
  const { theme = "system" } = useTheme()

  return (
    <Sonner
      theme={theme as ToasterProps["theme"]}
      className="toaster group"
      icons={{
        success: (
          <CircleCheck
            className="size-4"
          />
        ),
        info: (
          <Info
            className="size-4"
          />
        ),
        warning: (
          <TriangleAlert
            className="size-4"
          />
        ),
        error: (
          <OctagonXIcon
            className="size-4"
          />
        ),
        loading: (
          <Loader2
            className="size-4 animate-spin"
          />
        ),
      }}
      style={
        {
          "--normal-bg": "var(--popover)",
          "--normal-text": "var(--popover-foreground)",
          "--normal-border": "var(--border)",
          "--border-radius": "var(--radius)",
        } as React.CSSProperties
      }
      toastOptions={{
        classNames: {
          toast: "cn-toast",
          // a description's lines (one note or one listed value each) stay lines
          description: "whitespace-pre-line",
        },
        closeButtonAriaLabel,
      }}
      {...props}
    />
  )
}

export { Toaster }
