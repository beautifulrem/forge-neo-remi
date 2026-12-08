import type { ComponentProps } from "react"
import { LazyBoundary } from "@/components/LazyBoundary"
import { t } from "@/i18n"
import { retryableLazy } from "@/lib/retryable-lazy"
import type { Lightbox } from "./Lightbox"

const InnerLightbox = retryableLazy(() => import("./Lightbox").then((m) => ({ default: m.Lightbox })))

export function LazyLightbox(props: ComponentProps<typeof Lightbox>) {
  return (
    <LazyBoundary resetKey={props.open} errorMessage={t("The dialog could not be shown")} onError={() => props.onOpenChange(false)}>
      <InnerLightbox {...props} />
    </LazyBoundary>
  )
}
