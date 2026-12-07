/** Wraps a prompt editor with the optional tag-chips view and prompt tools bar. */
import { Suspense } from "react"
import type { PromptDecoratorProps } from "@/features/prompt-editor/PromptDecorators"
import { retryableLazy } from "@/lib/retryable-lazy"
import { useToolsConfig } from "./api"
import { usePromptViews, viewKey } from "./view-store"

const PromptToolbar = retryableLazy(() => import("./PromptToolbar"))
const ChipsView = retryableLazy(() => import("./chips/ChipsView"))

export function PromptToolsDecorator(props: PromptDecoratorProps) {
  const config = useToolsConfig()
  const key = viewKey(props.kind, props.label)
  const stored = usePromptViews((s) => s.views[key])
  const on = Boolean(config?.tools.enabled) && (config?.tools.toolbar !== "Main prompts only" || Boolean(props.main))
  const chips = on && stored === "chips"

  return (
    <div data-slot="prompt-tools" className="flex min-w-0 flex-col gap-1">
      <div hidden={chips} className="min-w-0">
        {props.children}
      </div>
      {chips && config ? (
        <Suspense fallback={<div aria-hidden className="min-h-16 rounded-sm bg-field" />}>
          <ChipsView {...props} config={config} />
        </Suspense>
      ) : null}
      {on && config ? (
        <Suspense fallback={<div aria-hidden className="h-6" />}>
          <PromptToolbar {...props} config={config} viewKey={key} view={chips ? "chips" : "text"} />
        </Suspense>
      ) : null}
    </div>
  )
}
