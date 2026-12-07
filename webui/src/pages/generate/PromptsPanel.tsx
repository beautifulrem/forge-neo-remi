/**
 * Prompt, negative prompt and styles of the form (below the scripts of the
 * `prompt_before` slot, e.g. Prompt Anchor), with "paste parameters"
 * (from the prompt text, or the last generation when it is empty; off while
 * the negative prompt has text with `paste_safe_guard`), "clear"
 * (confirmed) and image drops that read the image's parameters.
 */
import { formatShortcut } from "@/app/commands"
import { ClipboardPaste, Eraser } from "@/components/icons"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { useClientOption } from "@/api/app-options"
import { ConfirmDialog, preloadConfirmDialog } from "@/components/ConfirmDialog"
import { TooltipButton } from "@/components/TooltipButton"
import { PromptField } from "@/features/prompt-editor/PromptField"
import { StylesField } from "@/features/prompt-editor/styles/StylesField"
import { findByInfotext } from "@/features/send-to/result-actions"
import { PROMPT_BEFORE_SLOT } from "@/ui/form-index"
import { useForm, useFormState } from "@/ui/hooks"
import { Slot } from "@/ui/layout/Slot"
import type { MultiChoiceNode, TextNode } from "@/ui/schema"
import { usePasteParameters } from "./paste-parameters"

export function PromptsPanel({ prompt, negative, styles }: { prompt: TextNode | null; negative: TextNode | null; styles: MultiChoiceNode | null }) {
  const { t } = useTranslation()
  const { store } = useForm()
  const [confirmClear, setConfirmClear] = useState(false)
  const paste = usePasteParameters()
  const index = useFormState((s) => s.index)
  const stepsRef = findByInfotext(index, "Steps")
  const steps = useFormState((s) => (stepsRef ? Number(s.values[stepsRef[0]]?.[stepsRef[1]] ?? 0) || undefined : undefined))
  const selectedStyles = useFormState((s) => s.values.core?.styles)
  // `paste_safe_guard`: reading parameters is off while the negative prompt has text (it would be replaced).
  const safeGuard = useClientOption("paste_safe_guard")
  const negativeFilled = useFormState((s) => (negative ? String(s.values.core?.[negative.name] ?? "").trim() !== "" : false))
  const styleList = Array.isArray(selectedStyles) ? (selectedStyles as string[]) : []

  if (!prompt && !negative) return null

  return (
    <section aria-label={t("Prompts")} className="flex flex-col gap-3">
      <Slot section={PROMPT_BEFORE_SLOT} />
      {prompt ? (
        <PromptField
          node={prompt}
          kind="positive"
          steps={steps}
          styles={styleList}
          minLines={4}
          onDropImage={(file) => void paste.fromImage(file)}
          actions={
            <>
              <TooltipButton
                size="icon-xs"
                label={t("Read parameters from the prompt, or from the last generation when it is empty")}
                disabled={safeGuard && negativeFilled}
                onClick={() => void paste.fromText(String(store.getState().values.core?.[prompt.name] ?? ""))}
              >
                <ClipboardPaste />
              </TooltipButton>
              <TooltipButton size="icon-xs" label={t("Clear prompts")} onClick={() => setConfirmClear(true)} onIntent={preloadConfirmDialog}>
                <Eraser />
              </TooltipButton>
            </>
          }
        />
      ) : null}
      {negative ? <PromptField node={negative} kind="negative" steps={steps} styles={styleList} onDropImage={(file) => void paste.fromImage(file)} /> : null}
      {styles ? <StylesField node={styles} prompt={prompt?.name} negative={negative?.name} /> : null}

      <ConfirmDialog
        open={confirmClear}
        onOpenChange={setConfirmClear}
        title={t("Clear both prompts?")}
        description={t("The prompt and the negative prompt are emptied. Undo with {{keys}} in each editor.", { keys: formatShortcut("Mod+Z") })}
        confirmLabel={t("Clear")}
        destructive
        onConfirm={() => {
          setConfirmClear(false)
          const cleared: Record<string, string> = {}
          if (prompt) cleared[prompt.name] = ""
          if (negative) cleared[negative.name] = ""
          store.getState().setValues("core", cleared)
        }}
      />
    </section>
  )
}
