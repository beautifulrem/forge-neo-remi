/** img2img stage: Source / Result switch over the image editor, staging controls, or results. */
import { type ReactNode, useEffect } from "react"
import { useTranslation } from "react-i18next"
import { ImageDown, Images, Layers, PencilRuler } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { Toggle } from "@/components/ui/toggle"
import { useSession } from "@/features/gallery/session-store"
import { cn } from "@/lib/utils"
import { ImageEditor } from "../ImageEditor"
import { MAX_STAGED_CANDIDATES, requestStagingFocus, useCanvasStaging, wireImg2imgStaging } from "../state/staging"
import { useImg2imgStageView } from "./stage-view"
import { IMG2IMG, setCoreValues, setSizeFromImage, setSourceImage, useImg2imgBinding, useImg2imgEditorProps, useModeLayers } from "./use-img2img"

function ViewSwitch({ view, onChange }: { view: "source" | "result"; onChange: (view: "source" | "result") => void }) {
  const { t } = useTranslation()
  const options = [
    { value: "source" as const, label: t("Source"), icon: PencilRuler },
    { value: "result" as const, label: t("Result"), icon: Images },
  ]
  return (
    <div role="tablist" aria-label={t("Image view")} className="inline-flex shrink-0 items-center gap-0.5 rounded-lg bg-muted p-0.5">
      {options.map(({ value, label, icon: Icon }) => (
        <button
          key={value}
          type="button"
          role="tab"
          aria-selected={view === value}
          aria-controls={view === value ? `img2img-stage-${value}` : undefined}
          id={`img2img-stage-tab-${value}`}
          onClick={() => onChange(value)}
          onKeyDown={(e) => {
            if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return
            e.preventDefault()
            const next = value === "source" ? "result" : "source"
            onChange(next)
            document.getElementById(`img2img-stage-tab-${next}`)?.focus()
          }}
          tabIndex={view === value ? 0 : -1}
          className={cn(
            "flex h-6 items-center gap-1.5 rounded-md px-2.5 text-xs font-medium whitespace-nowrap text-muted-foreground transition-colors outline-none select-none",
            "hover:text-foreground focus-visible:ring-3 focus-visible:ring-focus-ring",
            "aria-selected:bg-card aria-selected:text-foreground aria-selected:inset-ring aria-selected:inset-ring-muted-foreground dark:aria-selected:bg-accent",
          )}
        >
          <Icon className="size-3.5" aria-hidden />
          {label}
        </button>
      ))}
    </div>
  )
}

const STAGE_LABEL = "hidden @[32rem]/actions:inline @[46rem]/actions:hidden @[54rem]/actions:inline"

export function Img2imgStage({ result, actions, leading, trailing, className }: { result: ReactNode; actions?: ReactNode; leading?: ReactNode; trailing?: ReactNode; className?: string }) {
  const { t } = useTranslation()
  const binding = useImg2imgBinding()
  const layers = useModeLayers(binding)
  const editor = useImg2imgEditorProps(binding, layers)
  const [view, setView] = useImg2imgStageView(binding ? [binding.background, ...binding.layers.map((l) => l.param)] : undefined)
  const stayOnCanvas = useCanvasStaging((s) => s.stayOnCanvas)
  const setStayOnCanvas = useCanvasStaging((s) => s.setStayOnCanvas)
  const sessionItems = useSession((s) => s.items)
  const img2imgItems = sessionItems.filter((i) => i.tab === "img2img" && !i.role)
  const canvas = Boolean(binding && layers.canvas)
  const shown = canvas ? view : "result"

  useEffect(() => {
    void import("../ui/Editor")
    wireImg2imgStaging()
  }, [])

  const stageLatest = () => {
    const latestJobId = img2imgItems[0]?.jobId
    if (!latestJobId) return
    const batch = img2imgItems.filter((i) => i.jobId === latestJobId).slice(0, MAX_STAGED_CANDIDATES)
    if (batch.length === 0) return
    requestStagingFocus(IMG2IMG)
    useCanvasStaging.getState().stageCandidates(IMG2IMG, batch.map((i) => ({ fileId: i.fileId, width: i.width, height: i.height, infotext: i.infotext })))
    setView("source")
  }

  return (
    <div className={cn("flex min-h-0 flex-col gap-2", className)}>
      <div className="flex min-h-7 flex-wrap items-center gap-1">
        {leading}
        {canvas ? <ViewSwitch view={shown} onChange={setView} /> : null}
        {canvas && editor.image ? (
          <>
            <Toggle size="sm" pressed={stayOnCanvas} onPressedChange={setStayOnCanvas} aria-label={t("Stage in canvas")} title={t("Stage results in canvas")} className="h-7 gap-1 px-2 text-xs">
              <Layers className="size-3.5" aria-hidden />
              <span className={STAGE_LABEL}>{t("Stage in canvas")}</span>
            </Toggle>
            {shown === "result" && img2imgItems.length > 0 ? (
              <Button variant="ghost" size="sm" className="h-7 gap-1 px-2 text-xs" aria-label={t("Stage latest result")} title={t("Stage latest result")} onClick={stageLatest}>
                <ImageDown className="size-3.5" aria-hidden />
                <span className={STAGE_LABEL}>{t("Stage latest result")}</span>
              </Button>
            ) : null}
          </>
        ) : null}
        {shown === "result" && actions ? (
          <div className="@container/actions order-last flex min-w-0 grow basis-full items-center gap-1 @[46rem]/actions:order-none @[46rem]/actions:min-w-[21rem] @[46rem]/actions:basis-0">{actions}</div>
        ) : (
          <div className="min-w-0 flex-1" />
        )}
        {trailing ? <div className="ml-auto flex items-center">{trailing}</div> : null}
      </div>
      {shown === "source" && binding ? (
        <div role="tabpanel" id="img2img-stage-source" aria-labelledby="img2img-stage-tab-source" className="flex flex-1 flex-col">
          <ImageEditor
            docKey={IMG2IMG}
            pendingKey={IMG2IMG}
            label={t("Source image")}
            className="min-h-64 flex-1"
            fill
            {...editor}
            onImageChange={(img) => setSourceImage(binding, img?.id ?? null, img)}
            onLayerChange={(key, id) => setCoreValues({ [key]: id })}
            onUseImageSize={setSizeFromImage}
          />
        </div>
      ) : (
        <div role={canvas ? "tabpanel" : undefined} id="img2img-stage-result" aria-labelledby={canvas ? "img2img-stage-tab-result" : undefined} className="flex min-h-0 flex-1 flex-col">
          {result}
        </div>
      )}
    </div>
  )
}
