import { Suspense } from "react"
import { ErrorBoundary } from "@/components/ErrorBoundary"
import { Skeleton } from "@/components/ui/skeleton"
import { ParamField } from "../Field"
import { useFieldParam } from "../hooks"
import type { Json, WidgetNode } from "../schema"
import { getWidget } from "../widgets"
import { JsonInput } from "./Json"
// fallback for an unknown image_list widget only: loaded when one is needed
import { ImageListInput } from "../lazy-views"

export function Custom({ node }: { node: WidgetNode }) {
  const field = useFieldParam<Json>(node)
  const { id, param, label, disabled } = field
  const Widget = getWidget(node.widget)

  if (!Widget) {
    // Unknown widget: still editable, so the value is never lost.
    if (node.type === "image_list") return <ImageListInput node={node} />
    if (import.meta.env.DEV) console.warn(`[ui] no widget named "${node.widget}" in src/widgets`)
    return <JsonInput node={node} />
  }

  return (
    <ParamField field={field}>
      <ErrorBoundary inline>
        <Suspense fallback={<Skeleton className="h-16 w-full" />}>
          {/* oxlint-disable-next-line react/static-components -- a stable lazy component from the widget registry */}
          <Widget
            id={id}
            label={label}
            value={param.value}
            onChange={param.setValue}
            props={node.props ?? {}}
            node={node}
            disabled={disabled}
          />
        </Suspense>
      </ErrorBoundary>
    </ParamField>
  )
}
