/** Output file helpers: download, open in a new tab, copy text. */
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { t } from "@/i18n"

/** Saves an output file through the browser (the server names it). */
export function downloadFile(fileId: string) {
  const link = document.createElement("a")
  link.href = api.downloadUrl(fileId)
  // No value: the browser keeps the server's Content-Disposition file name.
  link.setAttribute("download", "")
  link.rel = "noopener"
  document.body.append(link)
  link.click()
  link.remove()
}

export function openInNewTab(fileId: string) {
  // pi-lens-ignore: no-open-redirect -- a same-origin /files URL built from the file id, not a caller-supplied URL
  window.open(api.fileUrl(fileId), "_blank", "noopener,noreferrer")
}

export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    return false
  }
}

export async function copyWithToast(text: string, success = t("Copied"), error = t("Could not copy")): Promise<boolean> {
  const ok = await copyText(text)
  if (ok) toast.success(success)
  else toast.error(error)
  return ok
}
