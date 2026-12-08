import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { api } from "@/api/endpoints"
import * as toasts from "@/lib/toast"
import { FormProvider, OwnerProvider } from "@/ui/context"
import { createFormStore } from "@/ui/form-store"
import type { CustomNode } from "@/ui/schema"
import { widgetKeys } from "../_lib/i18n"
import TaskRunner from "./index"
import zh from "./locales/zh-CN.json"
import source from "./index.tsx?raw"

const OWNER = "page:caption"
const NODE: CustomNode = { type: "custom", name: "run", label: "", widget: "task-runner", props: {}, default: null }
const PROPS = { action: "caption", label: "Caption image", interval: 120 }

type Answer = Record<string, unknown>
const json = (body: unknown) => new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } })
const status = (state: string, extra: Answer = {}) => ({ id: "t1", name: "caption", state, progress: null, text: null, error: null, done: ["completed", "failed", "cancelled"].includes(state), ...extra })

/** Answers per action from queues; records every request. */
function server(answers: Record<string, Answer[]>) {
  const calls: { action: string; body: Answer }[] = []
  vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const request = input as Request
    const action = new URL(request.url).pathname.split("/").at(-1)!
    calls.push({ action, body: (await request.json()) as Answer })
    const queue = answers[action] ?? []
    return json(queue.length > 1 ? queue.shift() : (queue[0] ?? {}))
  })
  return calls
}

function setup(formId = `page:caption-${Math.random()}`) {
  const store = createFormStore(formId, { persistDrafts: false })
  store.getState().load([{ owner: OWNER, layout: null, defaults: { image: "img-1" } }])
  render(
    <FormProvider formId={formId} store={store}>
      <OwnerProvider owner={OWNER}>
        <TaskRunner value={null} onChange={() => {}} props={PROPS} node={NODE} disabled={false} id="run" label="" />
      </OwnerProvider>
    </FormProvider>,
  )
  return store
}

describe("task-runner widget", () => {
  afterEach(() => vi.restoreAllMocks())

  it("starts the task, shows its progress and applies the result once it ends", async () => {
    const calls = server({
      caption: [{ __outputs__: { "task:caption": status("queued") } }],
      __task__: [
        { __outputs__: { "task:caption": null } }, // the mount's resume check
        { __outputs__: { "task:caption": status("running", { progress: 0.5, text: { text: "{{index}}/{{total}}", params: { index: 1, total: 2 } } }) } },
        { caption_out: { value: "a cat" }, __outputs__: { "task:caption": status("completed", { progress: 1 }), result: "done" } },
      ],
    })
    const store = setup()
    await waitFor(() => expect(calls).toHaveLength(1))
    expect(calls[0]).toMatchObject({ action: "__task__", body: { task: "caption", resume: true } })

    fireEvent.click(screen.getByRole("button", { name: "Caption image" }))
    await waitFor(() => {
      expect(screen.getByText("1/2")).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Caption image" })).toBeDisabled()
      expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "50")
      // the live region announces the state, not every progress tick
      expect(screen.getByRole("status")).toHaveTextContent(/^Caption image: Running…$/)
    })
    await waitFor(() => expect(store.getState().values[OWNER]?.caption_out).toBe("a cat"))
    expect(store.getState().outputs[OWNER]?.result).toBe("done")
    expect(calls.slice(1).map((call) => call.action)).toEqual(["caption", "__task__", "__task__"])
    expect(calls[1]!.body).toMatchObject({ values: { image: "img-1" } })
    expect(calls[2]!.body).toMatchObject({ task: "caption", id: "t1" })
    await waitFor(() => expect(screen.getByRole("button", { name: "Caption image" })).toBeEnabled())
    expect(screen.queryByRole("progressbar")).not.toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent("Caption image: Finished"))
  })

  it("stops spinning when the server refuses to report the task", async () => {
    let polls = 0
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const action = new URL((input as Request).url).pathname.split("/").at(-1)!
      if (action === "caption") return json({ __outputs__: { "task:caption": status("running") } })
      polls += 1
      if (polls === 1) return json({ __outputs__: { "task:caption": null } }) // the mount's resume check
      return new Response(JSON.stringify({ detail: "no task t1" }), { status: 404, headers: { "Content-Type": "application/json" } })
    })
    const store = setup()
    await waitFor(() => expect(polls).toBe(1))
    fireEvent.click(screen.getByRole("button", { name: "Caption image" }))
    await waitFor(() => expect(store.getState().outputs[OWNER]?.["task:caption"]).toMatchObject({ state: "failed", done: true, error: "It is no longer there." }))
    await waitFor(() => expect(screen.getByRole("button", { name: "Caption image" })).toBeEnabled())
    expect(polls).toBe(2) // refused once: not asked again
  })

  it("keeps following a task while the session is signed out", async () => {
    let polls = 0
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const action = new URL((input as Request).url).pathname.split("/").at(-1)!
      if (action === "caption") return json({ __outputs__: { "task:caption": status("running") } })
      polls += 1
      if (polls === 1) return json({ __outputs__: { "task:caption": null } }) // the mount's resume check
      if (polls === 2) return new Response(JSON.stringify({ detail: "sign in" }), { status: 401, headers: { "Content-Type": "application/json" } })
      return json({ __outputs__: { "task:caption": status("completed", { progress: 1 }) } })
    })
    const store = setup()
    await waitFor(() => expect(polls).toBe(1))
    fireEvent.click(screen.getByRole("button", { name: "Caption image" }))
    await waitFor(() => expect(store.getState().outputs[OWNER]?.["task:caption"]).toMatchObject({ state: "completed", done: true }), { timeout: 5000 })
    expect(polls).toBe(3)
  }, 10_000)

  it("applies the result of a task that ended while no view followed it (a reload)", async () => {
    const calls = server({
      __task__: [{ caption_out: { value: "late cat" }, __outputs__: { "task:caption": status("completed", { progress: 1 }) } }],
    })
    const store = setup()
    await waitFor(() => expect(store.getState().values[OWNER]?.caption_out).toBe("late cat"))
    expect(calls).toHaveLength(1)
    expect(calls[0]).toMatchObject({ action: "__task__", body: { task: "caption", resume: true } })
  })

  it("follows a task that already runs when it mounts, and cancels it", async () => {
    const calls = server({
      __task__: [
        { __outputs__: { "task:caption": status("running") } },
        { __outputs__: { "task:caption": status("running", { cancelling: true }) } },
        { __outputs__: { "task:caption": status("cancelled") }, __toast__: { level: "info", message: "Cancelled" } },
      ],
      __cancel__: [{ __outputs__: { "task:caption": status("running", { cancelling: true }) } }],
    })
    setup()
    const cancel = await screen.findByRole("button", { name: "Cancel" })
    expect(screen.getByText("Running…")).toBeInTheDocument()
    fireEvent.click(cancel)
    await waitFor(() => expect(calls.some((call) => call.action === "__cancel__" && call.body.task === "caption")).toBe(true))
    await waitFor(() => expect(screen.queryByRole("button", { name: /Cancel/ })).not.toBeInTheDocument())
  })

  it("shows why a task failed", async () => {
    server({
      caption: [{ __outputs__: { "task:caption": status("queued") } }],
      __task__: [{ __outputs__: { "task:caption": null } }, { __outputs__: { "task:caption": status("failed", { error: "out of memory" }) } }],
    })
    setup()
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Caption image" }))
    })
    expect(await screen.findByRole("alert")).toHaveTextContent("Failed: out of memory")
  })

  it("shows the values a task refused in the UI language", async () => {
    const { i18n } = await import("@/i18n")
    i18n.addResource("zh-CN", "server", "unknown model {{name}}", "未知模型 {{name}}")
    const errors = [{ owner: OWNER, param: "model", message: "unknown model 'x'", template: "unknown model {{name}}", params: { name: "'x'" } }]
    server({
      caption: [{ __outputs__: { "task:caption": status("queued") } }],
      __task__: [{ __outputs__: { "task:caption": null } }, { __outputs__: { "task:caption": status("failed", { error: "unknown model 'x'", errors }) } }],
    })
    await i18n.changeLanguage("zh-CN")
    try {
      setup()
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Caption image" }))
      })
      expect(await screen.findByRole("alert")).toHaveTextContent("失败：未知模型 'x'")
    } finally {
      await i18n.changeLanguage("en")
    }
  })

  // The card named them in the UI language while the toast joined their English messages.
  it("names the values a task refused in its toast too, in the UI language", async () => {
    const { i18n } = await import("@/i18n")
    i18n.addResource("zh-CN", "server", "Failed: {{error}}", "失败：{{error}}")
    i18n.addResource("zh-CN", "server", "unknown model {{name}}", "未知模型 {{name}}")
    i18n.addResource("zh-CN", "server", "unknown style {{name}}", "未知样式 {{name}}")
    const errors = [
      { owner: OWNER, param: "model", message: "unknown model 'x'", template: "unknown model {{name}}", params: { name: "'x'" } },
      { owner: OWNER, param: "style", message: "unknown style 'y'", template: "unknown style {{name}}", params: { name: "'y'" } },
    ]
    const english = "unknown model 'x'; unknown style 'y'"
    server({
      caption: [{ __outputs__: { "task:caption": status("queued") } }],
      __task__: [
        { __outputs__: { "task:caption": null } },
        { __outputs__: { "task:caption": status("failed", { error: english, errors }) }, __toast__: { level: "error", message: { text: "Failed: {{error}}", params: { error: english } } } },
      ],
    })
    const shown = vi.spyOn(toasts, "showToast").mockImplementation(() => {})
    await i18n.changeLanguage("zh-CN")
    try {
      setup()
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Caption image" }))
      })
      await waitFor(() => expect(shown).toHaveBeenCalled())
      expect(shown.mock.calls[0]!.slice(0, 2)).toEqual(["error", "失败：未知模型 'x' · 未知样式 'y'"])
    } finally {
      await i18n.changeLanguage("en")
    }
  })

  // The live region joined the label and the state with a colon of its own, a half-width one in Chinese.
  it("announces the state after its label with the UI language's colon", async () => {
    const { i18n } = await import("@/i18n")
    server({
      caption: [{ __outputs__: { "task:caption": status("queued") } }],
      __task__: [{ __outputs__: { "task:caption": null } }, { __outputs__: { "task:caption": status("running") } }],
    })
    await i18n.changeLanguage("zh-CN")
    try {
      setup()
      await act(async () => {
        fireEvent.click(screen.getByRole("button", { name: "Caption image" }))
      })
      await waitFor(() => expect(screen.getByRole("status")).toHaveTextContent(/^Caption image：(?:排队中|运行中…)$/))
    } finally {
      await i18n.changeLanguage("en")
    }
  })

  it("follows a replacement task id when a new task supersedes a running one", async () => {
    const polled: string[] = []
    vi.spyOn(api, "action").mockImplementation(async (_owner, _action, body) => {
      const id = String((body as { id?: string }).id ?? "")
      polled.push(id)
      return {
        __outputs__: {
          "task:caption": id === "t2" ? status("completed", { id: "t2", done: true }) : status("running", { id: "t1", done: false }),
        },
      }
    })
    const { followTask } = await import("./follow")
    const store = createFormStore("follow-replace", { persistDrafts: false })
    const ctx = { store, tab: "ext/test" }
    const first = followTask(ctx, OWNER, "caption", "t1", 5)
    const second = followTask(ctx, OWNER, "caption", "t2", 5)
    await Promise.all([first, second])
    expect(polled).toContain("t2")
    expect(store.getState().outputs[OWNER]?.["task:caption"]).toMatchObject({ id: "t2", state: "completed", done: true })
  })

  it("translates every chrome string", () => {
    const catalog = zh as Record<string, string>
    expect(widgetKeys(source).filter((key) => !catalog[key])).toEqual([])
  })
})
