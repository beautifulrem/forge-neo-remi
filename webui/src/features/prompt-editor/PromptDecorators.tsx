/** Wraps a prompt editor with the lazy prompt-tools toolbar and tag-chips view. */
import { type ReactNode, Suspense } from "react"
import { ErrorBoundary } from "@/components/ErrorBoundary"
import { retryableLazy } from "@/lib/retryable-lazy"
import type { PromptKind } from "./facets"
import type { PromptEditorHandle } from "./PromptEditor"

export type PromptDecoratorProps = {
  children: ReactNode
  value: string
  setValue: (value: string) => void
  kind: PromptKind
  editor: () => PromptEditorHandle | null
  label: string
  disabled: boolean
  fieldId: string
  main?: boolean
}

const LazyPromptToolsDecorator = retryableLazy(() => import("@/features/prompt-tools/PromptToolsDecorator").then((m) => ({ default: m.PromptToolsDecorator })))

export function PromptDecorators(props: PromptDecoratorProps) {
  return (
    <ErrorBoundary fallback={props.children}>
      <Suspense fallback={props.children}>
        <LazyPromptToolsDecorator {...props} />
      </Suspense>
    </ErrorBoundary>
  )
}
