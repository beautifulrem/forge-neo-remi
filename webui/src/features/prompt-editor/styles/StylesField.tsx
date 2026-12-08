/**
 * The form's `styles` multiselect plus "apply styles to the prompts"
 * (materialize: writes the selected styles into the prompts and clears the
 * selection, all or nothing: with a prompt locked, the styles stay selected
 * and still apply when the job runs) and the style editor.
 */
import { Pencil, Stamp } from "@/components/icons"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { LazyBoundary } from "@/components/LazyBoundary"
import { TooltipButton } from "@/components/TooltipButton"
import { useForm, useFormState } from "@/ui/hooks"
import { RenderNode } from "@/ui/Renderer"
import type { MultiChoiceNode } from "@/ui/schema"
import { retryableLazy } from "@/lib/retryable-lazy"
import { failureText } from "@/features/errors/error-text"

type StylesFieldProps = {
  node: MultiChoiceNode
  /** Param names of the prompts the styles apply to. */
  prompt?: string
  negative?: string
}

const StyleEditorDialog = retryableLazy(() => import("./StyleEditorDialog").then((m) => ({ default: m.StyleEditorDialog })))

export function StylesField({ node, prompt = "prompt", negative = "negative_prompt" }: StylesFieldProps) {
  const { t } = useTranslation()
  const { store } = useForm()
  const [editing, setEditing] = useState(false)
  // mounted from the first opening on: closing the editor (Esc) keeps an unsaved draft
  const [editorMounted, setEditorMounted] = useState(false)
  const selected = useFormState((s) => s.values.core?.[node.name])
  const count = Array.isArray(selected) ? selected.length : 0

  const currentPrompts = () => {
    const core = store.getState().values.core ?? {}
    return { prompt: String(core[prompt] ?? ""), negative: String(core[negative] ?? "") }
  }

  const materialize = async () => {
    const core = store.getState().values.core ?? {}
    const names = Array.isArray(core[node.name]) ? (core[node.name] as string[]) : []
    if (names.length === 0) return
    const current = currentPrompts()
    try {
      // The server applies styles exactly as generation does.
      const next = await api.styles.apply({ prompt: current.prompt, negative_prompt: current.negative, styles: names })
      store.getState().setValues("core", { [prompt]: next.prompt, [negative]: next.negative_prompt, [node.name]: [] }, { whole: true })
    } catch (error) {
      toast.error(t("Could not apply the styles"), { description: failureText(error) })
    }
  }

  return (
    <div className="flex items-end gap-1.5">
      <div className="min-w-0 flex-1">
        <RenderNode node={node} />
      </div>
      <TooltipButton variant="outline" size="icon" className="shrink-0" label={t("Apply the selected styles to the prompts")} onClick={() => void materialize()} disabled={count === 0}>
        <Stamp />
      </TooltipButton>
      <TooltipButton
        variant="outline"
        size="icon"
        className="shrink-0"
        label={t("Edit styles")}
        onClick={() => {
          setEditing(true)
          setEditorMounted(true)
        }}
      >
        <Pencil />
      </TooltipButton>
      {editorMounted ? (
        <LazyBoundary resetKey={editing} errorMessage={t("The dialog could not be shown")} onError={() => { setEditorMounted(false); setEditing(false) }}>
          <StyleEditorDialog
            open={editing}
            onOpenChange={setEditing}
            currentPrompts={currentPrompts}
            initial={Array.isArray(selected) && typeof selected[0] === "string" ? selected[0] : null}
          />
        </LazyBoundary>
      ) : null}
    </div>
  )
}
