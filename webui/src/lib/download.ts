/** Triggers a browser file download from an in-memory string or JSON payload. */
export function downloadText(content: string, filename: string, type = "application/json") {
  const url = URL.createObjectURL(new Blob([content], { type }))
  const link = document.createElement("a")
  link.href = url
  link.download = filename
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function downloadJson(data: unknown, filename: string) {
  downloadText(`${JSON.stringify(data, null, 2)}\n`, filename, "application/json")
}

/** Reads and parses a JSON file; returns `null` when the file is unreadable or invalid JSON. */
export async function readJsonFile<T = unknown>(file: File): Promise<T | null> {
  try {
    return JSON.parse(await file.text()) as T
  } catch {
    return null
  }
}
