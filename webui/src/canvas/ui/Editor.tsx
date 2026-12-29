/** Lazy image editor shell: syncs document background/layers with form values, uploads, and fullscreen dialog. */
import { useEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { useClientOption } from "@/api/app-options"
import { api } from "@/api/endpoints"
import { Maximize2 } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogTitle } from "@/components/ui/dialog"
import { failureText } from "@/features/errors/error-text"
import { i18n } from "@/i18n"
import { showToast } from "@/lib/toast"
import { cn } from "@/lib/utils"
import { pendingWrite } from "@/ui/pending-writes"
import { describeFile, imageFiles, previewUrlOf, releaseUpload, type UploadInfo, uploadFile, useUploadInfo } from "@/ui/uploads"
import type { LayerKind } from "../core/modes"
import { disposeDocument, getDocument, loadImage } from "../engine/registry"
import { type StagedCandidate, useCanvasStaging } from "../state/staging"
import type { ImageEditorProps } from "../types"
import { EditorBody } from "./EditorBody"
import { useDocValue } from "./use-editor-hotkeys"

const errorText = (error: unknown) =>
  error instanceof DOMException && error.name === "EncodingError" ? i18n.t("The image could not be read.") : failureText(error)

export default function Editor(props: ImageEditorProps) {
  const { t } = useTranslation()
  const doc = getDocument(props.docKey, props.pendingKey)
  useEffect(() => {
    if (!props.disposeOnUnmount) return
    return () => disposeDocument(props.docKey)
  }, [props.docKey, props.disposeOnUnmount])
  const screenBrush = useClientOption("forge_canvas_consistent_brush")
  const plain = useClientOption("forge_canvas_plain")
  const plainColor = useClientOption("forge_canvas_plain_color")
  const toolbarAlways = useClientOption("forge_canvas_toolbar_always")
  const canvasHeight = useClientOption("forge_canvas_height")
  const [uploading, setUploading] = useState(0)
  const [maximized, setMaximized] = useState(false)
  const [failed, setFailed] = useState<{ id: string; retrying: boolean } | null>(null)
  const [attempt, setAttempt] = useState(0)
  const imageUrl = useUploadInfo(props.image)?.url ?? null
  const loadedId = useDocValue(doc, (d) => d.imageId)
  const ready = loadedId === props.image
  const loadFailed = props.image !== null && failed?.id === props.image
  const retrying = loadFailed && failed.retrying
  const busy = uploading > 0 || (props.image !== null && !ready && !loadFailed)

  const handlers = useRef({ onLayerChange: props.onLayerChange, onImageChange: props.onImageChange })
  const group = useRef<HTMLDivElement>(null)
  useEffect(() => {
    handlers.current = { onLayerChange: props.onLayerChange, onImageChange: props.onImageChange }
  })
  useEffect(() => {
    doc.bindHandlers({
      onCommit: (key, id) => handlers.current.onLayerChange?.(key, id),
      onSyncError: (error) => showToast("error", t("Could not upload the canvas layer"), errorText(error)),
    })
  }, [doc, t])

  useEffect(() => {
    const id = props.image
    if (id === doc.imageId) return
    if (!id) {
      doc.setBackground(null, { width: 0, height: 0 }, null)
      return
    }
    if (!imageUrl) return
    let cancelled = false
    loadImage(imageUrl).then(
      (image) => {
        if (cancelled) return
        setFailed(null)
        const size = { width: image.naturalWidth, height: image.naturalHeight }
        describeFile(id, size)
        doc.setBackground(image, size, id)
      },
      (error) => {
        if (cancelled) return
        doc.setBackground(null, { width: 0, height: 0 }, null)
        setFailed({ id, retrying: false })
        showToast("error", t("Could not load the image"), errorText(error))
      },
    )
    return () => {
      cancelled = true
    }
  }, [doc, props.image, imageUrl, attempt, t])

  const layerValues = JSON.stringify(Object.entries(props.layers ?? {}).map(([k, l]) => [k, l.kind, l.value]))
  useEffect(() => {
    if (!ready || !doc.hasImage) return
    let cancelled = false
    for (const [key, kind, value] of JSON.parse(layerValues) as [string, LayerKind, string | null][]) {
      const current = doc.layer(key)
      if (value === (current?.sync.value ?? null)) continue
      if (value === null) {
        if (current) doc.resetLayer(key)
        continue
      }
      loadImage(previewUrlOf(value) ?? api.fileUrl(value)).then(
        (image) => { if (!cancelled && doc.layer(key)?.sync.value !== value) doc.loadLayer(key, kind, image, value) },
        (error) => { if (!cancelled) showToast("error", t("Could not load the image"), errorText(error)) },
      )
    }
    return () => {
      cancelled = true
    }
  }, [doc, ready, layerValues, t])

  const bgSeq = useRef(0)

  const uploadBackground = (file: File) => {
    const seq = ++bgSeq.current
    const write = async () => {
      setUploading((n) => n + 1)
      let uploaded: UploadInfo | undefined
      let committed = false
      try {
        const info = await uploadFile(file, () => seq === bgSeq.current)
        uploaded = info
        if (seq !== bgSeq.current) return
        const image = await loadImage(info.url ?? api.fileUrl(info.id))
        if (seq !== bgSeq.current) return
        const size = { width: image.naturalWidth, height: image.naturalHeight }
        await doc.flush().catch(() => {})
        if (seq !== bgSeq.current) return
        doc.setBackground(image, size, info.id)
        await handlers.current.onImageChange?.({ id: info.id, ...size })
        committed = true
      } catch (error) {
        if (seq === bgSeq.current) showToast("error", t("Upload failed"), errorText(error))
      } finally {
        if (uploaded && !committed) releaseUpload(uploaded.id, uploaded)
        setUploading((n) => n - 1)
      }
    }
    return props.pendingKey ? pendingWrite(props.pendingKey, write) : write()
  }

  const onFiles = (files: File[]) => {
    const [first] = imageFiles(files)
    if (first) void uploadBackground(first)
  }

  const onBlank = () => {
    const size = props.blankSize
    if (!size) return
    const c = document.createElement("canvas")
    c.width = size.width
    c.height = size.height
    const ctx = c.getContext("2d")
    if (!ctx) return
    ctx.fillStyle = "#ffffff"
    ctx.fillRect(0, 0, size.width, size.height)
    c.toBlob((blob) => {
      c.width = c.height = 0
      if (blob) void uploadBackground(new File([blob], "blank.png", { type: "image/png" }))
    }, "image/png")
  }

  const onRemove = async () => {
    const seq = ++bgSeq.current
    await doc.flush().catch(() => {})
    if (seq !== bgSeq.current) return
    doc.setBackground(null, { width: 0, height: 0 }, null)
    handlers.current.onImageChange?.(null)
  }

  const onRetry = () => {
    setFailed((cur) => cur && { ...cur, retrying: true })
    setAttempt((n) => n + 1)
  }

  const onAcceptStaged = async (candidate: StagedCandidate) => {
    const seq = ++bgSeq.current
    setUploading((n) => n + 1)
    try {
      const image = await loadImage(previewUrlOf(candidate.fileId) ?? api.fileUrl(candidate.fileId))
      if (seq !== bgSeq.current) return
      const size = { width: image.naturalWidth, height: image.naturalHeight }
      describeFile(candidate.fileId, size)
      await doc.flush().catch(() => {})
      if (seq !== bgSeq.current) return
      doc.setBackground(image, size, candidate.fileId)
      useCanvasStaging.getState().discardAll(props.docKey)
      handlers.current.onImageChange?.({ id: candidate.fileId, ...size })
      showToast("success", t("Accepted candidate as new base layer"))
    } catch (error) {
      if (seq === bgSeq.current) showToast("error", t("Could not load the image"), errorText(error))
    } finally {
      setUploading((n) => n - 1)
    }
  }

  const body = (inDialog: boolean) => (
    <EditorBody
      key={props.docKey}
      doc={doc}
      editor={props}
      screenBrush={screenBrush}
      plainColor={plain ? plainColor : null}
      toolbarAlways={toolbarAlways || inDialog}
      maximized={inDialog}
      onMaximize={setMaximized}
      busy={busy}
      ready={ready}
      loadFailed={loadFailed}
      retrying={retrying}
      onRetry={onRetry}
      onFiles={onFiles}
      onBlank={onBlank}
      onRemove={() => void onRemove()}
      onAcceptStaged={(c) => void onAcceptStaged(c)}
    />
  )

  return (
    <div
      ref={group}
      role="group"
      aria-label={props.label ?? t("Image editor")}
      data-fill={props.fill ? "" : undefined}
      className={cn("relative min-h-0 overflow-hidden rounded-md border border-transparent bg-canvas", props.error && "border-destructive", props.className)}
      style={props.fill ? undefined : { height: props.height ?? canvasHeight }}
    >
      {maximized ? (
        <div className="flex size-full flex-col items-center justify-center gap-2 p-4 text-center text-sm text-muted-foreground">
          <Maximize2 className="size-5 opacity-60" aria-hidden />
          <p>{t("Editing in full screen")}</p>
          <Button variant="outline" size="sm" onClick={() => setMaximized(false)}>{t("Exit full screen")}</Button>
        </div>
      ) : (
        body(false)
      )}
      <Dialog open={maximized} onOpenChange={setMaximized}>
        <DialogContent
          showCloseButton={false}
          finalFocus={() => group.current?.querySelector<HTMLElement>(`button[aria-label="${CSS.escape(t("Edit in full screen"))}"]`) ?? true}
          className="top-0 left-0 flex h-dvh max-h-none w-screen max-w-none translate-x-0 translate-y-0 gap-0 rounded-none bg-canvas p-0 pr-[env(safe-area-inset-right)] pb-[env(safe-area-inset-bottom)] pl-[env(safe-area-inset-left)] ring-0 sm:max-w-none"
        >
          <DialogTitle className="sr-only">{props.label ?? t("Image editor")}</DialogTitle>
          <DialogDescription className="sr-only">{t("Press Escape or F to exit full screen.")}</DialogDescription>
          {maximized ? body(true) : null}
        </DialogContent>
      </Dialog>
    </div>
  )
}
