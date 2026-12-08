import { retryableLazy } from "@/lib/retryable-lazy"

export const LazyLightbox = retryableLazy(() => import("./Lightbox").then((m) => ({ default: m.Lightbox })))
