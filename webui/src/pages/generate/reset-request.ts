/**
 * "Reset all parameters" requests: the form, and the theme, language and pane sizes this browser
 * keeps (`ui-reset.ts`, docs/remi-webui/usage.md "Where Data Is Stored"); at once, or after asking
 * (`ResetFormDialog`) when prompts, images or such a choice would be lost.
 */
import { create } from "zustand"
import type { GenerateTab } from "@/features/progress/run-controller"
import { resetForm, resetLosesWork } from "./run-helpers"
import { hasStoredPreferences, resetPreferences } from "./ui-reset"

/** The form waiting for the user's confirmation, if any. */
export const useResetRequest = create<{ tab: GenerateTab | null }>()(() => ({ tab: null }))

/** The form back to its defaults, and the browser's appearance, language and pane sizes. */
export function resetAll(tab: GenerateTab) {
  resetForm(tab)
  resetPreferences()
}

/** Resets now, or asks first when prompts, images or a kept appearance, language or pane size would be lost. */
export function requestReset(tab: GenerateTab) {
  if (resetLosesWork(tab) || hasStoredPreferences()) useResetRequest.setState({ tab })
  else resetAll(tab)
}
