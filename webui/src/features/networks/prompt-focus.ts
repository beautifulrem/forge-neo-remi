/** Tracks which prompt editor (positive or negative) was focused last without pulling form-store into shell. */
import { useEffect } from "react"
import { create } from "zustand"
import { type PromptTarget, useNetworksUi } from "./store"

type FocusState = { kind: PromptTarget }

/** The kind of the prompt editor focused last. */
export const useFocusedPrompt = create<FocusState>()(() => ({ kind: "positive" }))

async function editorKind(editor: HTMLElement): Promise<PromptTarget> {
  const [{ EditorView }, { promptKind }] = await Promise.all([import("@codemirror/view"), import("@/features/prompt-editor/facets")])
  const view = EditorView.findFromDOM(editor)
  return view?.state.facet(promptKind) ?? "positive"
}

function onFocusIn(event: FocusEvent) {
  const target = event.target
  if (!(target instanceof Element)) return
  const editor = target.closest<HTMLElement>(".cm-editor")
  if (!editor?.closest('[data-slot="prompt-editor"]')) return
  void editorKind(editor).then((kind) => {
    useFocusedPrompt.setState({ kind })
    // focusing a prompt hands the choice back to the focus
    useNetworksUi.getState().setTarget(null)
  })
}

let listeners = 0

/** Follows prompt-editor focus while mounted (any number of callers). */
export function useTrackPromptFocus() {
  useEffect(() => {
    if (listeners++ === 0) document.addEventListener("focusin", onFocusIn)
    return () => {
      if (--listeners === 0) document.removeEventListener("focusin", onFocusIn)
    }
  }, [])
}
