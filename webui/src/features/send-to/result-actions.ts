/** Pure result actions with toast feedback: reuse seed, apply parameters, send to, save. */
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import type { FormTab } from "@/api/types"
import { failureText } from "@/features/errors/error-text"
import { downloadFile } from "@/features/gallery/files"
import type { PasteResult } from "@/features/infotext/paste"
import { t } from "@/i18n"
import { runChangeEffects } from "@/ui/actions"
import type { FormIndex } from "@/ui/form-index"
import { getFormStore } from "@/ui/form-store"
import { infotextValue } from "@/ui/infotext"
import { lockNote } from "@/ui/locks"
import { formOf, type SendItem, type SendTarget, sendTo, sendToReference } from "./send-to"

export function findByInfotext(index: FormIndex, key: string): [owner: string, name: string] | null {
  for (const [owner, nodes] of index.inputs) {
    for (const [name, node] of nodes) if (node.infotext === key) return [owner, name]
  }
  return null
}

export function reuseSeed(tab: FormTab, infotext: string | null | undefined): "reused" | "missing" | "kept" {
  const seed = infotextValue(infotext, "Seed")
  const store = getFormStore(tab)
  const target = findByInfotext(store.getState().index, "Seed")
  if (seed === null || !target) return "missing"
  const [owner, name] = target
  if (store.getState().setValues(owner, { [name]: seed }).length > 0) return "kept"
  runChangeEffects({ store, tab }, owner, [name])
  return "reused"
}

const TARGET_LABEL: Record<SendTarget, string> = { txt2img: "txt2img", img2img: "img2img", inpaint: "Inpaint", extras: "Extras" }

function lockDescription(target: SendTarget, { locked }: PasteResult): { description?: string } {
  const note = lockNote(getFormStore(formOf(target)).getState().index, locked)
  return note ? { description: note } : {}
}

export function applyParameters(tab: SendTarget, infotext: string) {
  const id = toast.loading(t("Reading parameters…"))
  sendTo(tab, { infotext }, {})
    .then((res) => toast.success(t("Parameters applied: {{count}}", { count: res.count }), { id, ...lockDescription(tab, res) }))
    .catch((error: unknown) => toast.error(t("Could not read the parameters"), { id, description: failureText(error) }))
}

export function sendWithFeedback(target: SendTarget, item: SendItem) {
  const where = t(TARGET_LABEL[target])
  const id = toast.loading(t("Sending to {{target}}…", { target: where }))
  sendTo(target, item)
    .then((res) => toast.success(t("Sent to {{target}}", { target: where }), { id, ...lockDescription(target, res) }))
    .catch((error: unknown) => toast.error(t("Could not send to {{target}}", { target: where }), { id, description: failureText(error) }))
}

export function sendToReferenceWithFeedback(items: readonly SendItem[], preferredTab?: "txt2img" | "img2img") {
  sendToReference(items, preferredTab)
    .then((res) => {
      const note = res.tab ? lockNote(getFormStore(res.tab).getState().index, res.locked) : undefined
      if (!res.owner) toast.warning(t("No ImageStitch reference slot found on this form"))
      else if (res.added === 0) {
        if (note) toast.info(note)
        else toast.info(t("All selected images are already in Reference Images ({{total}} total)", { total: res.total }))
      } else {
        toast.success(t("Added {{count}} images to Reference Images ({{total}} total)", { count: res.added, total: res.total }), note ? { description: note } : undefined)
      }
    })
    .catch((error: unknown) => toast.error(t("Could not send to Reference Images"), { description: failureText(error) }))
}

export async function saveResults(fileIds: readonly string[], zip = false) {
  const id = toast.loading(t("Saving…"))
  try {
    const res = await api.saveOutputs({ ids: [...fileIds], zip })
    if (zip && res.zip) downloadFile(res.zip)
    toast.success(t("Saved: {{count}}", { count: res.saved.length }), { id })
  } catch (error) {
    toast.error(t("Could not save"), { id, description: failureText(error) })
  }
}
