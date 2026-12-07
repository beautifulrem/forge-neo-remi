/** Opening, editing, and enqueuing jobs against generation forms. */
import { toast } from "sonner"
import { create } from "zustand"
import { createJSONStorage, persist } from "zustand/middleware"
import { api } from "@/api/endpoints"
import { ApiError, validationErrors } from "@/api/http"
import { keys, queryClient } from "@/api/queries"
import type { FormTab, JobDetail, ParamValues, TabSchema } from "@/api/types"
import { navigate } from "@/app/router"
import { errorText, toastInvalid } from "@/features/errors/error-text"
import type { PasteEntry } from "@/features/infotext/paste"
import { DOUBLE_PRESS_MS } from "@/features/progress/run-machine"
import { deliver } from "@/features/send-to/send-to"
import { t } from "@/i18n"
import { isRecord } from "@/lib/persist"
import { getFormStore } from "@/ui/form-store"
import { lockNote } from "@/ui/locks"
import { flushPendingWrites } from "@/ui/pending-writes"
import { jobRequest, missingInputs } from "@/ui/tab"

export type EditSession = { jobId: string; seq: number; tab: FormTab; title: string }
type EditState = { sessions: Partial<Record<FormTab, EditSession>>; saving: Partial<Record<FormTab, boolean>> }

const FORM_TABS: readonly FormTab[] = ["txt2img", "img2img", "extras"]

function isSession(tab: string, v: unknown): v is EditSession {
  return isRecord(v) && v.tab === tab && FORM_TABS.includes(tab as FormTab) && typeof v.jobId === "string" && typeof v.seq === "number" && Number.isFinite(v.seq) && typeof v.title === "string"
}

export const useQueueEdit = create<EditState>()(
  persist(() => ({ sessions: {}, saving: {} }) as EditState, {
    name: "remi-queue-edit",
    version: 1,
    storage: createJSONStorage(() => sessionStorage),
    partialize: ({ sessions }) => ({ sessions }),
    merge: (persisted, current) => {
      const sessions = isRecord(persisted) && isRecord(persisted.sessions) ? persisted.sessions : {}
      return { ...current, sessions: Object.fromEntries(Object.entries(sessions).filter(([tab, session]) => isSession(tab, session))) }
    },
  }),
)

export function jobEntries(job: Pick<JobDetail, "core" | "scripts">): PasteEntry[] {
  const scripts = Object.entries(job.scripts ?? {}).filter((entry): entry is [string, ParamValues] => entry[1] !== null && typeof entry[1] === "object" && !Array.isArray(entry[1]))
  return [{ owner: "core", values: job.core ?? {} }, ...scripts.map(([owner, values]) => ({ owner, values }))]
}

const message = (error: unknown) => errorText(error, { 404: t("The job was removed meanwhile."), 422: t("Check the marked fields.") })

export async function openJob(jobId: string): Promise<void> {
  const id = toast.loading(t("Opening the job…"))
  try {
    const job = await api.jobs.get(jobId)
    const editing = job.status === "queued"
    useQueueEdit.setState((s) => {
      const sessions = { ...s.sessions }
      if (editing) sessions[job.tab] = { jobId: job.id, seq: job.seq, tab: job.tab, title: job.name || job.summary || "" }
      else delete sessions[job.tab]
      return { sessions }
    })
    const { count, locked } = await deliver(job.tab, jobEntries(job))
    const note = lockNote(getFormStore(job.tab).getState().index, locked)
    toast.success(editing ? t("Editing queued job #{{seq}}", { seq: job.seq }) : t("Parameters applied: {{count}}", { count }), { id, ...(note ? { description: note } : {}) })
  } catch (error) {
    toast.error(t("Could not open the job"), { id, description: message(error) })
  }
}

export function cancelEdit(tab: FormTab) {
  useQueueEdit.setState((s) => {
    const sessions = { ...s.sessions }
    delete sessions[tab]
    return { sessions }
  })
}

async function prepareRequest(tab: FormTab, failTitle: string) {
  const schema = queryClient.getQueryData<TabSchema>(keys.schema(tab))
  if (!schema) return null
  const store = getFormStore(tab)
  try {
    await flushPendingWrites(tab)
  } catch (error) {
    toast.error(failTitle, { description: errorText(error) })
    return null
  }
  const request = jobRequest(store, schema)
  const missing = missingInputs(schema, request)
  if (missing.length > 0) {
    store.getState().setErrors(missing)
    toastInvalid(missing, store.getState().index)
    return null
  }
  return { store, request }
}

function reportValidation(store: ReturnType<typeof getFormStore>, error: unknown): boolean {
  const errors = validationErrors(error)
  if (!errors) return false
  store.getState().setErrors(errors)
  toastInvalid(errors, store.getState().index)
  return true
}

export async function saveEdit(tab: FormTab): Promise<boolean> {
  const session = useQueueEdit.getState().sessions[tab]
  if (!session) return false
  const prepared = await prepareRequest(tab, t("Could not update the job"))
  if (!prepared) return false
  const { store, request } = prepared
  useQueueEdit.setState((s) => ({ saving: { ...s.saving, [tab]: true } }))
  try {
    await api.jobs.updateParams(session.jobId, { core: request.core, scripts: request.scripts })
    store.getState().clearErrors()
    cancelEdit(tab)
    void queryClient.invalidateQueries({ queryKey: keys.jobs })
    void queryClient.invalidateQueries({ queryKey: keys.queueItems })
    toast.success(t("Queued job #{{seq}} updated", { seq: session.seq }), { action: { label: t("Open queue"), onClick: () => navigate({ name: "queue" }) } })
    return true
  } catch (error) {
    if (!reportValidation(store, error)) {
      if (error instanceof ApiError && (error.status === 409 || error.status === 404)) {
        cancelEdit(tab)
        toast.error(t("Job #{{seq}} already started or was removed", { seq: session.seq }), {
          description: t("Your changes are still in the form: generate or add them to the queue as a new job."),
        })
      } else {
        toast.error(t("Could not update the job"), { description: message(error) })
      }
    }
    return false
  } finally {
    useQueueEdit.setState((s) => ({ saving: { ...s.saving, [tab]: false } }))
  }
}

const pressed = new Map<FormTab, { at: number; job: Promise<string | null> }>()

export function enqueueForm(tab: FormTab): Promise<string | null> {
  const at = Date.now()
  const last = pressed.get(tab)
  if (last && at - last.at >= 0 && at - last.at < DOUBLE_PRESS_MS) return last.job
  const job = enqueue(tab)
  const press = { at, job }
  pressed.set(tab, press)
  const done = () => {
    if (pressed.get(tab) === press) pressed.delete(tab)
  }
  void job.then(done, done)
  return job
}

async function enqueue(tab: FormTab): Promise<string | null> {
  const prepared = await prepareRequest(tab, t("Could not queue the job"))
  if (!prepared) return null
  const { store, request } = prepared
  try {
    const created = await api.jobs.create(request)
    store.getState().clearErrors()
    const queued = queryClient.getQueryData<unknown[]>(keys.queueItems)?.length
    toast.success(t("Added to the queue as #{{seq}}", { seq: created.seq }), {
      description: queued ? t("{{count}} jobs were waiting", { count: queued }) : undefined,
      action: { label: t("Open queue"), onClick: () => navigate({ name: "queue" }) },
    })
    void queryClient.invalidateQueries({ queryKey: keys.queueItems })
    return created.job_id
  } catch (error) {
    if (!reportValidation(store, error)) toast.error(t("Could not queue the job"), { description: message(error) })
    return null
  }
}
