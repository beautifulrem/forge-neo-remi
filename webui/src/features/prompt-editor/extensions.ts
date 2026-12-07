/** CodeMirror extensions for prompt editing: key commands, highlighting, bracket lint, and completions. */
import { acceptCompletion, autocompletion, closeCompletion, completionStatus } from "@codemirror/autocomplete"
import { defaultKeymap, history, historyKeymap } from "@codemirror/commands"
import { type Diagnostic, linter } from "@codemirror/lint"
import { Compartment, type Extension, Prec, RangeSet } from "@codemirror/state"
import { Decoration, type DecorationSet, EditorView, keymap, ViewPlugin, type ViewUpdate } from "@codemirror/view"
import { t } from "@/i18n"
import { type Edit, editAttention } from "@/ui/prompt/attention"
import { minimalChange, type PromptKeyOptions } from "@/ui/prompt/editing"
import { moveTags } from "@/ui/prompt/reorder"
import { completionSources, type DecoratedCompletion, withAcceptKey } from "./completion-registry"
import { bracketProblems, type PromptTokenKind, tokenizePrompt } from "./tokenize"

function applyEdit(view: EditorView, edit: Edit | null, userEvent: string): boolean {
  if (!edit) return false
  view.dispatch({ changes: minimalChange(view.state.doc.toString(), edit.text), selection: { anchor: edit.from, head: edit.to }, userEvent, scrollIntoView: true })
  return true
}

export function promptCommands(options: () => PromptKeyOptions): Extension {
  const attention = (v: EditorView, dir: 1 | -1) => {
    const { from, to } = v.state.selection.main
    applyEdit(v, editAttention(v.state.doc.toString(), from, to, dir, options().attention), "input.attention")
    return true
  }
  const move = (v: EditorView, dir: 1 | -1) => {
    if (!options().move) return false
    const { from, to } = v.state.selection.main
    return applyEdit(v, moveTags(v.state.doc.toString(), from, to, dir), "move.tags")
  }
  return [
    history({ newGroupDelay: 600 }),
    Prec.high(keymap.of([
      { key: "Mod-ArrowUp", run: (v) => attention(v, 1) },
      { key: "Mod-ArrowDown", run: (v) => attention(v, -1) },
      { key: "Alt-ArrowLeft", run: (v) => move(v, -1) },
      { key: "Alt-ArrowRight", run: (v) => move(v, 1) },
    ])),
    keymap.of([...historyKeymap, ...defaultKeymap.filter((b) => b.key !== "Mod-Enter")]),
  ]
}

const CLASS: Record<PromptTokenKind, string> = {
  bracket: "cm-prompt-bracket", "bracket-error": "cm-prompt-bracket-error", weight: "cm-prompt-weight", schedule: "cm-prompt-schedule",
  extra: "cm-prompt-extra", "extra-weight": "cm-prompt-weight", keyword: "cm-prompt-keyword", wildcard: "cm-prompt-wildcard", comment: "cm-prompt-comment", escape: "cm-prompt-escape",
}
const marks = new Map<string, Decoration>()
const mark = (cls: string) => marks.get(cls) ?? marks.set(cls, Decoration.mark({ class: cls })).get(cls)!

function decorate(text: string): DecorationSet {
  return RangeSet.of(
    tokenizePrompt(text)
      .filter((tk) => tk.to > tk.from)
      .map((tk) => mark(tk.kind === "bracket" ? `${CLASS.bracket} ${CLASS.bracket}-${(tk.depth ?? 0) % 3}` : CLASS[tk.kind]).range(tk.from, tk.to)),
    true,
  )
}

export const promptHighlight = ViewPlugin.fromClass(
  class {
    decorations: DecorationSet
    constructor(view: EditorView) { this.decorations = decorate(view.state.doc.toString()) }
    update(u: ViewUpdate) { if (u.docChanged) this.decorations = decorate(u.state.doc.toString()) }
  },
  { decorations: (p) => p.decorations },
)

export function bracketDiagnostics(text: string): Diagnostic[] {
  return bracketProblems(text).map((p) => ({
    from: p.from, to: p.to, severity: "warning", source: "brackets",
    message: p.kind === "unclosed" ? t("“{{char}}” is never closed", { char: p.char }) : t("Unmatched “{{char}}”", { char: p.char }),
  }))
}

export const bracketLint: Extension = linter((v) => bracketDiagnostics(v.state.doc.toString()), { delay: 250 })

const closeWhenUnfocused = ViewPlugin.fromClass(
  class {
    blurred = false
    view: EditorView
    constructor(view: EditorView) { this.view = view }
    update(u: ViewUpdate) {
      if (!this.blurred || u.view.hasFocus || completionStatus(u.state) !== "active") return
      queueMicrotask(() => { if (!this.view.hasFocus && completionStatus(this.view.state) === "active") closeCompletion(this.view) })
    }
  },
  { eventHandlers: { blur() { this.blurred = true }, focus() { this.blurred = false } } },
)

export function completionExtension(): Extension {
  const sources = completionSources()
  if (!sources.length) return []
  return [
    autocompletion({
      override: sources.map((e) => e.source),
      icons: false,
      maxRenderedOptions: 100,
      optionClass: (c) => (c as DecoratedCompletion).className ?? "",
      addToOptions: [{ position: 80, render: (c) => (c as DecoratedCompletion).decorate?.() ?? null }],
    }),
    Prec.highest(keymap.of([
      { key: "Tab", run: (v) => withAcceptKey("Tab", () => acceptCompletion(v)) },
      { key: "Enter", run: (v) => withAcceptKey("Enter", () => acceptCompletion(v)) },
    ])),
    closeWhenUnfocused,
  ]
}

export const completionSlot = new Compartment()
