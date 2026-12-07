/** Lazy entry point for the CodeMirror prompt editor. */
import { retryableLazy } from "@/lib/retryable-lazy"
export type { PromptEditorHandle } from "./PromptEditor"
export const LazyPromptEditor = retryableLazy(() => import("./PromptEditor"))
