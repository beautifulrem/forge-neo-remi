/** Gallery viewer side panel: file facts, actions, asset lineage film-strip, and generation parameters. */
import { useQuery } from "@tanstack/react-query"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { bootstrapQuery } from "@/api/queries"
import type { FormTab, GalleryCategory, GalleryItem } from "@/api/types"
import { ChevronRight, FileSearch, FolderOpen, GitBranch, History, Star, Trash2 } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { errorText } from "@/features/errors/error-text"
import { InfotextPanel } from "@/features/infotext/InfotextPanel"
import { parsedEntries } from "@/features/infotext/paste"
import { ON_BACKDROP, ON_BACKDROP_PRESSED } from "@/features/lightbox/tone"
import { deliver } from "@/features/send-to/send-to"
import { cn } from "@/lib/utils"
import { getFormStore } from "@/ui/form-store"
import { lockNote } from "@/ui/locks"
import { AssignBoardPopover } from "./BoardsBar"
import { CATEGORY_LABELS, formatBytes } from "./labels"
import { type LineageNode, lineageQuery, openInPngInfo, revealOutput, starOutputs } from "./queries"

function ThumbChip({ node, current = false, onClick }: { node: LineageNode; current?: boolean; onClick?: () => void }) {
  const { t } = useTranslation()
  const label = node.name ?? node.file_id
  return (
    <button
      type="button"
      disabled={current}
      title={current ? `${t("Current")} · ${label}` : t("Jump to {{name}}", { name: label })}
      onClick={onClick}
      className={cn(
        "group relative flex w-14 shrink-0 flex-col items-center gap-1 rounded-sm p-1 text-left transition-colors outline-none focus-visible:ring-3 focus-visible:ring-focus-ring",
        current ? "bg-white/12 ring-1 ring-white/75" : "bg-white/5 ring-1 ring-white/10 hover:bg-white/12 hover:ring-white/30",
      )}
    >
      <div className="relative aspect-square w-12 overflow-hidden rounded-sm bg-black/50">
        <img src={api.thumbUrl(node.file_id, 128)} alt={label} className="size-full object-cover" loading="lazy" />
      </div>
      <span className={cn("w-full truncate text-center font-mono text-[0.625rem]", current ? "font-medium text-white" : "text-white/75")}>
        {current ? t("Current") : node.relation || node.tab || "—"}
      </span>
    </button>
  )
}

export function LineageStrip({ item, onSelectImage, onClose }: { item: GalleryItem; onSelectImage?: (fileId: string) => void; onClose: () => void }) {
  const { t } = useTranslation()
  const [loadingJob, setLoadingJob] = useState(false)
  const { data } = useQuery(lineageQuery(item.id))

  const ancestors = data?.ancestors ?? []
  const descendants = data?.descendants ?? []
  const siblings = data?.siblings ?? []
  const sourceJobId = data?.item?.job_id ?? item.job_id ?? null
  if (ancestors.length === 0 && descendants.length === 0 && siblings.length === 0 && !sourceJobId) return null

  const jumpTo = (fileId: string) => {
    if (onSelectImage) onSelectImage(fileId)
    else {
      onClose()
      openInPngInfo(fileId)
    }
  }

  const loadSourceJob = async () => {
    if (!sourceJobId || loadingJob) return
    setLoadingJob(true)
    try {
      const detail = await api.jobs.get(sourceJobId)
      const tab: FormTab = detail.tab === "img2img" || detail.tab === "extras" ? detail.tab : "txt2img"
      const entries = parsedEntries({ core: (detail.core ?? {}) as Record<string, unknown>, scripts: (detail.scripts ?? {}) as Record<string, Record<string, unknown>> })
      const { locked } = await deliver(tab, entries, {})
      onClose()
      const note = lockNote(getFormStore(tab).getState().index, locked)
      toast.success(t("Source job loaded into {{tab}}", { tab: t(CATEGORY_LABELS[tab]) }), note ? { description: note } : undefined)
    } catch (error) {
      toast.error(t("Could not load source job"), { description: errorText(error) })
    } finally {
      setLoadingJob(false)
    }
  }

  const currentNode: LineageNode = data?.item ?? {
    file_id: item.id, relation: "self", depth: 0, name: item.name, width: item.width, height: item.height,
    tab: item.tab, model: item.model, created_at: item.created_at, exists: true,
  }

  return (
    <section aria-label={t("Asset lineage")} className="flex flex-col gap-2 border-t border-white/10 pt-2.5">
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 text-xs font-semibold text-white/90">
          <GitBranch className="size-3.5 text-white/60" aria-hidden />
          {t("Asset lineage")}
        </span>
        {sourceJobId ? (
          <Button variant="ghost" size="xs" disabled={loadingJob} onClick={() => void loadSourceJob()} className={cn("h-6 gap-1 px-1.5 text-[0.6875rem]", ON_BACKDROP)}>
            <History className="size-3" aria-hidden />
            {t("Load source job")}
          </Button>
        ) : null}
      </div>
      {ancestors.length > 0 || descendants.length > 0 ? (
        <div className="-mx-1 -mt-1 flex items-center gap-1.5 overflow-x-auto p-1">
          {ancestors.length > 0 ? (
            <>
              <div className="flex items-center gap-1" aria-label={t("Parents")}>
                {ancestors.map((n) => <ThumbChip key={`anc-${n.file_id}`} node={n} onClick={() => jumpTo(n.file_id)} />)}
              </div>
              <ChevronRight className="size-3.5 shrink-0 text-white/40" aria-hidden />
            </>
          ) : null}
          <ThumbChip node={currentNode} current />
          {descendants.length > 0 ? (
            <>
              <ChevronRight className="size-3.5 shrink-0 text-white/40" aria-hidden />
              <div className="flex items-center gap-1" aria-label={t("Children")}>
                {descendants.map((n) => <ThumbChip key={`desc-${n.file_id}`} node={n} onClick={() => jumpTo(n.file_id)} />)}
              </div>
            </>
          ) : null}
        </div>
      ) : null}
      {siblings.length > 0 ? (
        <div className="flex flex-col gap-1">
          <span className="text-[0.6875rem] text-white/65">{t("Siblings")}</span>
          <div className="-mx-1 -mt-1 -mb-0.5 flex items-center gap-1 overflow-x-auto p-1">
            {siblings.map((n) => <ThumbChip key={`sib-${n.file_id}`} node={n} onClick={() => jumpTo(n.file_id)} />)}
          </div>
        </div>
      ) : null}
    </section>
  )
}

export function GalleryDetails({ item, onDelete, onClose, onSelectImage }: { item: GalleryItem; onDelete: (item: GalleryItem) => void; onClose: () => void; onSelectImage?: (fileId: string) => void }) {
  const { t, i18n } = useTranslation()
  const canOpenFolders = useQuery({ ...bootstrapQuery, select: (d) => d.features.includes("folders.open") }).data ?? false
  const created = new Date(item.created_at)
  const facts: [string, string][] = [
    [t("File"), item.name],
    [t("Size"), `${item.width ?? "?"} × ${item.height ?? "?"}`],
    [t("File size"), formatBytes(item.size, i18n.language)],
    [t("Created"), Number.isNaN(created.getTime()) ? item.created_at : created.toLocaleString(i18n.language)],
    [t("From"), t(CATEGORY_LABELS[item.category as GalleryCategory] ?? item.category)],
  ]
  if (item.model) facts.push([t("Model"), item.model])

  return (
    <div className="flex flex-col gap-3 text-white/90">
      <div className="flex items-center gap-1">
        <Button variant="ghost" size="sm" className={cn(ON_BACKDROP, ON_BACKDROP_PRESSED)} aria-pressed={item.starred} onClick={() => void starOutputs([item.id], !item.starred)}>
          <Star className={cn(item.starred && "fill-star text-star")} aria-hidden />
          {t("Star")}
        </Button>
        <Button variant="ghost" size="sm" className={ON_BACKDROP} onClick={() => { onClose(); openInPngInfo(item.id) }}>
          <FileSearch aria-hidden />
          {t("PNG Info")}
        </Button>
        {canOpenFolders ? (
          <Button variant="ghost" size="icon-sm" className={ON_BACKDROP} aria-label={t("Show in folder")} title={t("Show in folder")} onClick={() => void revealOutput(item.id)}>
            <FolderOpen />
          </Button>
        ) : null}
        <AssignBoardPopover fileIds={[item.id]} tone="light" />
        <Button variant="ghost" size="icon-sm" className={cn(ON_BACKDROP, "dark ml-auto hover:text-destructive")} aria-label={t("Remove…")} title={t("Remove…")} onClick={() => onDelete(item)}>
          <Trash2 />
        </Button>
      </div>
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
        {facts.map(([k, v]) => (
          <div key={k} className="contents">
            <dt className="text-white/55">{k}</dt>
            <dd className="min-w-0 truncate select-text" title={v}>{v}</dd>
          </div>
        ))}
      </dl>
      <LineageStrip item={item} onSelectImage={onSelectImage} onClose={onClose} />
      <InfotextPanel infotext={item.infotext} tone="light" className="[&_.bg-muted]:bg-white/10 [&_.text-muted-foreground]:text-white/55" />
    </div>
  )
}
