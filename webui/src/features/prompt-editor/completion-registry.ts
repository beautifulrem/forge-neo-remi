/** Completion source registry for prompt editors (no CodeMirror runtime cost on import). */
import type { Completion, CompletionSource } from "@codemirror/autocomplete"

export type CompletionEntry = { id: string; source: CompletionSource; priority: number }
export type DecoratedCompletion = Completion & { className?: string; decorate?: () => Node | null }

const entries = new Map<string, CompletionEntry>()
const listeners = new Set<() => void>()
let snapshot: readonly CompletionEntry[] = []
let acceptKey: "Tab" | "Enter" | null = null

function changed() {
  snapshot = [...entries.values()].sort((a, b) => b.priority - a.priority)
  listeners.forEach((fn) => fn())
}

export const completionAcceptKey = (): "Tab" | "Enter" | null => acceptKey
export function withAcceptKey<T>(key: "Tab" | "Enter" | null, run: () => T): T {
  acceptKey = key
  try { return run() } finally { acceptKey = null }
}

export function registerCompletionSource(id: string, source: CompletionSource, options: { priority?: number } = {}): () => void {
  const entry: CompletionEntry = { id, source, priority: options.priority ?? 0 }
  entries.set(id, entry)
  changed()
  return () => {
    if (entries.get(id) !== entry) return
    entries.delete(id)
    changed()
  }
}

export const completionSources = (): readonly CompletionEntry[] => snapshot
export function subscribeCompletionSources(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}
