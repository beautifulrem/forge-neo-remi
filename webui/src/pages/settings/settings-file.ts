/** Settings export as a downloaded JSON file. */
import { downloadJson } from "@/lib/download"
import { exportSettings } from "./settings-model"
import { useSettingsEditor } from "./settings-store"

/** `date` as YYYY-MM-DD on the user's clock (toISOString would give the UTC day). */
function localDay(date: Date): string {
  const pad = (value: number) => String(value).padStart(2, "0")
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`
}

/** Downloads the stored settings (only those differing from their defaults unless `all`). */
export function downloadSettings(all: boolean) {
  const { saved, schema } = useSettingsEditor.getState()
  const data = exportSettings(saved, schema?.defaults, { all })
  downloadJson(data, `remi-settings-${localDay(new Date())}.json`)
}
