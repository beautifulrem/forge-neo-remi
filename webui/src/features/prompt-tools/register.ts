/** Boot-time registration of the lazy prompt-tools completion engine and WS cache invalidation. */
import { queryClient } from "@/api/queries"
import { onWsEvent } from "@/api/ws"
import { registerCompletionSource } from "@/features/prompt-editor/completion-registry"
import { lazyModule, loadForUse } from "@/lib/lazy-module"

const CONFIG_KEY = ["prompt-tools", "config"] as const
const engine = lazyModule(() => import("./completion/source"))

const forgetCompletions = () => engine.get()?.clearCompletionCache()

registerCompletionSource(
  "prompt-tools",
  async (context) => {
    const mod = await loadForUse(engine)
    return mod ? mod.promptToolsCompletions(context) : null
  },
  { priority: 10 },
)

onWsEvent("options.changed", () => {
  forgetCompletions()
  void queryClient.invalidateQueries({ queryKey: CONFIG_KEY })
  void queryClient.invalidateQueries({ queryKey: ["prompt-tools", "lookup"] })
})
onWsEvent("model.loaded", () => void queryClient.invalidateQueries({ queryKey: CONFIG_KEY }))
onWsEvent("networks.changed", forgetCompletions)
onWsEvent("job.queued", () => {
  setTimeout(() => void queryClient.invalidateQueries({ queryKey: ["prompt-tools", "history"] }), 500)
})
