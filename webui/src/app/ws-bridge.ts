/** Connects the WebSocket to the rest of the app: query cache, progress store, toasts. */
import { useEffect } from "react"
import { toast } from "sonner"
import { flushPaintBatch } from "@/api/paint-batch"
import { createProgressGate } from "@/api/progress-gate"
import { useProgress } from "@/api/progress"
import { keys, queryClient } from "@/api/queries"
import type { JobChain, QueueStatus, StageStatus } from "@/api/types"
import { onPreviewFrame, onWsEvent, useWs } from "@/api/ws"
import { jobErrorText, serverText } from "@/features/errors/error-text"
import { networksFollowOptions } from "@/features/networks/store"
import { reloadServerCatalog, t } from "@/i18n"
import { noteText } from "@/features/queue/queries"
import type { Node, TabSchema } from "@/ui/schema"

/** Looks up one input's label in a tab schema without pulling `ui/tab` + `ui/form-index` into the shell. */
function findNodeLabel(node: Node | null | undefined, param: string): string | undefined {
  if (!node) return undefined
  if ("name" in node && node.name === param) return node.label ?? undefined
  if (node.type === "section" && node.enable?.name === param) return node.enable.label ?? undefined
  if ("children" in node) {
    for (const child of node.children) {
      const found = findNodeLabel(child, param)
      if (found !== undefined) return found
    }
  }
  return undefined
}

function schemaParamLabel(schema: TabSchema): (owner: string, param: string) => string | undefined {
  return (owner, param) => {
    const layout = owner === schema.core.owner ? schema.core.layout : schema.scripts.find((s) => s.id === owner)?.layout
    return findNodeLabel(layout, param)
  }
}

/** `model.loading` stages that end a load (besides the `model.loaded` event). */
const TERMINAL_STAGES = new Set(["done", "loaded", "error", "failed"])
/** Without any model event for this long, the quick-bar is released anyway. */
export const MODEL_LOADING_TIMEOUT_MS = 180_000

/** Blanket-refetch predicate that spares gallery lists (they get the bounded snapshot reset). */
const notGalleryList = (q: { queryKey: readonly unknown[] }) => !(q.queryKey[0] === "gallery" && q.queryKey[1] === "list")

export function useWsBridge() {
  useEffect(() => {
    const ws = useWs.getState()
    const progress = useProgress.getState()
    let greeted = false
    let loadingTimer: ReturnType<typeof setTimeout> | undefined
    const modelIdle = () => {
      clearTimeout(loadingTimer)
      progress.setModelLoading(null)
    }
    ws.connect()
    // A step's progress is drawn with its preview frame, in one animation frame (api/progress-gate).
    const gate = createProgressGate(progress.progress)
    // The events that end or replace the running job apply the held and queued steps first, so
    // none of them can bring the job back afterwards.
    const settle = () => {
      gate.flush()
      flushPaintBatch()
    }

    const invalidate = (...queryKeys: readonly (readonly unknown[])[]) => {
      for (const queryKey of queryKeys) void queryClient.invalidateQueries({ queryKey })
    }

    const offs = [
      onPreviewFrame(gate.frame),
      onWsEvent("job.queued", () => invalidate(keys.jobs, keys.queueItems)),
      onWsEvent("job.started", (e) => {
        // A new job: the previous job's last frame must not show.
        settle()
        useWs.getState().clearPreview()
        progress.started(e)
        invalidate(keys.jobs)
      }),
      onWsEvent("job.progress", gate.progress),
      onWsEvent("job.completed", (e) => {
        settle()
        // warnings: script steps that failed, and what the processing noted (a LoRA not found, a feature skipped)
        if (e.job_id in useProgress.getState().owned && e.warnings?.length)
          toast.warning(t("Finished with warnings"), { description: e.warnings.map((warning) => noteText(warning)).join("\n") })
        progress.completed(e)
        useWs.getState().clearPreview()
        invalidate(keys.jobs, keys.workers, ["outputs"])
        // The gallery merges the new outputs in (refetching every loaded page would be slow);
        // bursts coalesce into one refresh.
        if (e.outputs?.length) void import("@/features/library/cache").then((m) => m.queueNewOutputs())
      }),
      onWsEvent("outputs.changed", (e) => void import("@/features/library/cache").then((m) => m.onOutputsChanged(e.ids))),
      onWsEvent("job.failed", (e) => {
        settle()
        const mine = e.job_id in useProgress.getState().owned
        progress.failed(e)
        useWs.getState().clearPreview()
        invalidate(keys.jobs, keys.workers)
        // Cancelled / interrupted jobs (e.g. the queue was cleared) are not failures.
        const stopped = e.status === "cancelled" || e.status === "interrupted"
        // a failed job can still leave finished outputs behind
        if (e.outputs?.length) void import("@/features/library/cache").then((m) => m.queueNewOutputs())
        if (mine && !stopped) {
          // the form the job came from (loaded: this client queued it) names the refused values' fields
          const schema = e.tab ? queryClient.getQueryData<TabSchema>(keys.schema(e.tab)) : undefined
          toast.error(t("Generation failed"), { description: e.error ? jobErrorText(e.error, e.errors, undefined, schema ? schemaParamLabel(schema) : undefined) : undefined })
        }
      }),
      onWsEvent("queue.changed", (e) => {
        // Also sent right after a (re)connect: drops the progress of a job that ended while the socket was down.
        settle()
        if (e.running !== undefined) progress.syncRunning(e.running)
        queryClient.setQueryData<QueueStatus>(keys.queueStatus, (prev) => ({
          size: e.size ?? prev?.size ?? 0,
          paused: e.paused ?? prev?.paused ?? false,
          running: e.running ?? null,
        }))
        invalidate(keys.jobs, keys.queueItems)
      }),
      onWsEvent("options.changed", (e) => {
        // Network lists follow the preset (compatibility), LoRA weight / name and hidden-folder options.
        if (networksFollowOptions(e.keys)) invalidate(["networks"])
        // Checkpoints, modules, styles, and schemas follow option changes; form stores keep compatible values.
        invalidate(keys.options, keys.app, keys.models, keys.styles, ["schema"], ["page"], keys.workers)
      }),
      onWsEvent("model.loading", (e) => {
        if (TERMINAL_STAGES.has(e.stage.toLowerCase())) return modelIdle()
        progress.setModelLoading(e)
        clearTimeout(loadingTimer)
        loadingTimer = setTimeout(modelIdle, MODEL_LOADING_TIMEOUT_MS)
      }),
      onWsEvent("model.loaded", (e) => {
        modelIdle()
        invalidate(keys.workers)
        if (e.error) toast.error(t("Could not load the model"), { description: serverText(e.error) })
      }),
      onWsEvent("chain.updated", (e) => {
        const { type: _type, chain_id: chainId, ...rest } = e
        const chain = rest as Partial<JobChain>
        const runKey = [...keys.chains, "run", chainId] as const
        if (typeof chain.id === "string" && Array.isArray(chain.stages) && typeof chain.updated_at === "string" && chain.updated_at.length > 0) {
          const known = queryClient.getQueryData<JobChain>(runKey)
          if (!known?.updated_at || known.updated_at <= chain.updated_at) queryClient.setQueryData(runKey, chain as JobChain)
        } else invalidate(runKey)
        invalidate([...keys.chains, "list"])
      }),
      onWsEvent("chain.stage_completed", (e) => {
        const runKey = [...keys.chains, "run", e.chain_id] as const
        const known = queryClient.getQueryData<JobChain>(runKey)
        if (known && Array.isArray(known.stages)) {
          const stages = known.stages.map((stage) =>
            stage.index === e.stage_index
              ? {
                  ...stage,
                  status: e.status as StageStatus,
                  ...(e.cached !== undefined ? { cached: e.cached } : {}),
                  ...(e.job_id !== undefined ? { job_id: e.job_id } : {}),
                  ...(e.output_file_ids !== undefined ? { output_file_ids: e.output_file_ids } : {}),
                  ...(e.output_prompt !== undefined ? { output_prompt: e.output_prompt } : {}),
                }
              : stage,
          )
          queryClient.setQueryData<JobChain>(runKey, { ...known, stages })
        }
        invalidate(runKey, [...keys.chains, "list"])
      }),
      onWsEvent("networks.changed", () => invalidate(["networks"], keys.models)),
      // Events were lost: the server follows with a snapshot; refetch everything
      // shown — gallery lists get the bounded reset instead of a storm.
      onWsEvent("resync", () => {
        void import("@/features/library/cache").then((m) => m.resetGalleryForSnapshot())
        void queryClient.invalidateQueries({ predicate: notGalleryList })
      }),
      // A reconnect may follow a server restart: refresh everything the server owns.
      onWsEvent("hello", () => {
        if (greeted) {
          modelIdle()
          // gallery lists restart at their first page for the fresh snapshot —
          // inactive ones are dropped rather than refetched in a storm
          void import("@/features/library/cache").then((m) => m.resetGalleryForSnapshot())
          void queryClient.invalidateQueries({ predicate: notGalleryList })
          void reloadServerCatalog()
        }
        greeted = true
      }),
    ]

    // Reconnect promptly when the tab comes back or the network returns.
    const wake = () => {
      if (document.visibilityState === "visible" && useWs.getState().status === "reconnecting") useWs.getState().connect()
    }
    document.addEventListener("visibilitychange", wake)
    window.addEventListener("online", wake)

    return () => {
      offs.forEach((off) => off())
      gate.flush()
      clearTimeout(loadingTimer)
      document.removeEventListener("visibilitychange", wake)
      window.removeEventListener("online", wake)
      useWs.getState().disconnect()
    }
  }, [])
}
