/** Set an item's preview from session results, gallery (paged), or an uploaded image. */
import { useInfiniteQuery } from "@tanstack/react-query"
import { Check, ImageUp, Loader2 } from "@/components/icons"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { queryClient } from "@/api/queries"
import type { NetworkItem } from "@/api/types"
import { FitTabsList } from "@/components/FitTabsList"
import { QueryState } from "@/components/LoadFailed"
import { LoadMoreStatus } from "@/components/LoadMoreStatus"
import { Button } from "@/components/ui/button"
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { RadioGroup, RadioItemBase } from "@/components/ui/radio-group"
import { Skeleton } from "@/components/ui/skeleton"
import { Tabs, TabsContent, TabsTrigger } from "@/components/ui/tabs"
import { useFilePicker } from "@/components/use-file-picker"
import { failureText } from "@/features/errors/error-text"
import { useSession } from "@/features/gallery/session-store"
import { useActionMutation } from "@/lib/use-action-mutation"
import { cn } from "@/lib/utils"

function Thumbs({ ids, selected, onSelect, label }: { ids: readonly string[]; selected: string | null; onSelect: (id: string) => void; label: string }) {
  return (
    <RadioGroup
      aria-label={label}
      value={selected}
      onValueChange={(next) => typeof next === "string" && onSelect(next)}
      onKeyDown={(e) => {
        const delta: Record<string, number> = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }
        const cur = selected ? ids.indexOf(selected) : -1
        const next = e.key in delta ? (cur < 0 ? 0 : (cur + delta[e.key]! + ids.length) % ids.length) : e.key === "Home" ? 0 : e.key === "End" ? ids.length - 1 : -1
        if (next < 0 || !ids.length) return
        e.preventDefault()
        onSelect(ids[next]!)
        e.currentTarget.querySelectorAll<HTMLElement>("[role=radio]")[next]?.focus()
      }}
      className="grid grid-cols-[repeat(auto-fill,minmax(6.5rem,1fr))] gap-2 p-1.5"
    >
      {ids.map((id, index) => {
        const on = id === selected
        return (
          <RadioItemBase
            key={id}
            value={id}
            aria-label={`${label} ${index + 1}`}
            className={cn(
              "relative aspect-square overflow-hidden rounded-lg bg-checker ring-offset-2 ring-offset-background outline-none focus-visible:ring-3 focus-visible:ring-focus-ring",
              on ? "ring-2 ring-primary" : "hover:ring-2 hover:ring-primary/40",
            )}
          >
            <img src={api.thumbUrl(id, 192)} alt="" loading="lazy" decoding="async" className="size-full object-cover" />
            {on ? (
              <span className="absolute right-1 bottom-1 grid size-5 place-items-center rounded-full bg-primary text-primary-foreground">
                <Check className="size-3" strokeWidth={3} aria-hidden />
              </span>
            ) : null}
          </RadioItemBase>
        )
      })}
    </RadioGroup>
  )
}

const galleryQuery = {
  queryKey: ["outputs", "", "network-preview"] as const,
  queryFn: ({ pageParam, signal }: { pageParam: string | null; signal: AbortSignal }) => api.outputs(pageParam ? { cursor: pageParam } : {}, signal),
  initialPageParam: null as string | null,
  getNextPageParam: (page: { next_cursor?: string | null }) => page.next_cursor ?? undefined,
  staleTime: 30_000,
}

export function PreviewDialog({ item, open, onOpenChange }: { item: NetworkItem | null; open: boolean; onOpenChange: (open: boolean) => void }) {
  const { t } = useTranslation()
  const session = useSession((s) => s.items)
  const [tab, setTab] = useState("session")
  const [selected, setSelected] = useState<string | null>(null)
  const opening = open && item ? `${item.kind}:${item.name}` : null
  const [shownFor, setShownFor] = useState<string | null>(null)
  if (opening !== shownFor) {
    setShownFor(opening)
    if (opening) {
      setSelected(null)
      setTab(session.length ? "session" : "gallery")
    }
  }

  const gallery = useInfiniteQuery({ ...galleryQuery, enabled: open && tab === "gallery" })
  const apply = useActionMutation({
    mutationFn: async (input: { kind: string; name: string; source: { fileId: string } | { file: File } }) => {
      const fileId = "fileId" in input.source ? input.source.fileId : (await api.upload(input.source.file)).id
      return api.networks.setPreview(input.kind, input.name, fileId)
    },
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["networks"] })
      onOpenChange(false)
    },
    success: t("Preview updated"),
    error: t("Could not set the preview"),
    formatError: failureText,
  })

  const applyForItem = (source: { fileId: string } | { file: File }) => {
    if (item) apply.mutate({ kind: item.kind, name: item.name, source })
  }
  const uploadPicker = useFilePicker((image) => applyForItem({ file: image }), { accept: "image/*", testId: "preview-upload" })
  const galleryIds = (gallery.data?.pages ?? []).flatMap((p) => p.items).filter((o) => o.kind === "image").map((o) => o.id)
  const tabOpts = [
    { value: "session", label: t("This session") },
    { value: "gallery", label: t("Gallery") },
    { value: "upload", label: t("Upload") },
  ]
  const emptyMsg = (text: string) => <p className="px-4 py-10 text-center text-sm text-muted-foreground">{text}</p>

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="flex max-h-[min(calc(90dvh-env(safe-area-inset-top)-env(safe-area-inset-bottom)),48rem)] flex-col gap-4 sm:max-w-2xl">
        <DialogHeader className="pr-8">
          <DialogTitle className="truncate" title={item?.title}>{t("Preview of {{name}}", { name: item?.title ?? "" })}</DialogTitle>
          <DialogDescription>{t("Pick a result or upload an image. It is saved next to the model file.")}</DialogDescription>
        </DialogHeader>
        <Tabs value={tab} onValueChange={(v) => setTab(String(v))} className="flex min-h-0 flex-col">
          <FitTabsList aria-label={t("Preview source")} options={tabOpts} value={tab} onValueChange={setTab} className="w-fit max-w-full">
            {tabOpts.map((o) => <TabsTrigger key={o.value} value={o.value}>{o.label}</TabsTrigger>)}
          </FitTabsList>
          <TabsContent value="session" className="max-h-[50dvh] overflow-y-auto">
            {session.length ? <Thumbs ids={session.map((r) => r.fileId)} selected={selected} onSelect={setSelected} label={t("Result")} /> : emptyMsg(t("Results of this session appear here"))}
          </TabsContent>
          <TabsContent value="gallery" className="max-h-[50dvh] overflow-y-auto">
            <QueryState
              query={gallery}
              message={t("Could not load the gallery")}
              className="justify-center py-8"
              loading={
                <div className="grid grid-cols-[repeat(auto-fill,minmax(6.5rem,1fr))] gap-2 p-1.5" aria-busy="true">
                  {Array.from({ length: 8 }, (_, i) => <Skeleton key={i} className="aspect-square rounded-lg" />)}
                </div>
              }
            >
              {() =>
                galleryIds.length ? (
                  <div className="flex flex-col gap-3">
                    <Thumbs ids={galleryIds} selected={selected} onSelect={setSelected} label={t("Image")} />
                    {gallery.isFetchNextPageError ? (
                      <LoadMoreStatus loading={gallery.isFetchingNextPage} failed onRetry={() => void gallery.fetchNextPage()} />
                    ) : gallery.hasNextPage ? (
                      <Button variant="outline" size="sm" className="self-center" disabled={gallery.isFetchingNextPage} onClick={() => void gallery.fetchNextPage()}>
                        {gallery.isFetchingNextPage ? <Loader2 className="animate-spin" aria-hidden /> : null}
                        {t("Load more")}
                      </Button>
                    ) : null}
                  </div>
                ) : emptyMsg(t("No saved images yet"))
              }
            </QueryState>
          </TabsContent>
          <TabsContent value="upload">
            <button
              type="button"
              onClick={uploadPicker.open}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault()
                const image = [...e.dataTransfer.files].find((f) => f.type.startsWith("image/"))
                if (image) applyForItem({ file: image })
              }}
              className="flex w-full flex-col items-center justify-center gap-2 rounded-md border-2 border-dashed px-4 py-12 text-sm text-muted-foreground transition-colors outline-none hover:border-ring/50 hover:text-foreground focus-visible:ring-3 focus-visible:ring-focus-ring"
            >
              {apply.isPending ? <Loader2 className="size-6 animate-spin" aria-hidden /> : <ImageUp className="size-6" aria-hidden />}
              {t("Drop an image here or click to choose one")}
            </button>
            {uploadPicker.input}
          </TabsContent>
        </Tabs>
        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>{t("Cancel")}</Button>
          <Button disabled={!selected || !item || apply.isPending} onClick={() => selected && applyForItem({ fileId: selected })}>
            {apply.isPending ? <Loader2 className="animate-spin" aria-hidden /> : null}
            {t("Use as preview")}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
