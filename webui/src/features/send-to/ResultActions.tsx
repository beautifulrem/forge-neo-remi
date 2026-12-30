/** Actions on a result: download, save, open, copy/reuse parameters, Hires. fix, send to, and remove. */
import type { ReactNode } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { clientOption } from "@/api/app-options"
import type { FormTab } from "@/api/types"
import { ArrowRightLeft, Brush, ClipboardPaste, Copy, Download, Ellipsis, ExternalLink, FileArchive, ImagePlus, Images, Recycle, Save, Sparkles, Trash2 } from "@/components/icons"
import { TooltipButton } from "@/components/TooltipButton"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { copyWithToast, downloadFile, openInNewTab } from "@/features/gallery/files"
import { type ResultItem, useSession } from "@/features/gallery/session-store"
import { ON_BACKDROP } from "@/features/lightbox/tone"
import { upscaleResult } from "@/features/progress/run-controller"
import { cn } from "@/lib/utils"
import { applyParameters, reuseSeed, saveResults, sendToReferenceWithFeedback, sendWithFeedback } from "./result-actions"

type ResultActionsProps = {
  item: ResultItem | null
  tab: FormTab
  tone?: "light"
  removable?: boolean
  upscalable?: boolean
  onSent?: () => void
  collapsible?: boolean
  className?: string
}

export function ResultActions({ item, tab, tone, removable = true, upscalable = false, onSent, collapsible = false, className }: ResultActionsProps) {
  const { t } = useTranslation()
  const disabled = !item
  const infotext = item?.infotext ?? null
  const light = tone === "light" && ON_BACKDROP
  const send = (...args: Parameters<typeof sendWithFeedback>) => {
    sendWithFeedback(...args)
    onSent?.()
  }
  const sendImage = (target: "img2img" | "inpaint" | "extras", result: ResultItem) =>
    send(target, tab === "img2img" && !clientOption("allow_i2i_send_info") ? { fileId: result.fileId, width: result.width, height: result.height } : result)

  const secondary: { label: string; icon: ReactNode; disabled: boolean; run: () => void }[] = [
    { label: t("Open in new tab"), icon: <ExternalLink />, disabled, run: () => item && openInNewTab(item.fileId) },
    { label: t("Copy generation parameters"), icon: <Copy />, disabled: !infotext, run: () => { if (infotext) void copyWithToast(infotext) } },
    {
      label: t("Reuse seed"),
      icon: <Recycle />,
      disabled: !infotext,
      run: () => {
        const res = reuseSeed(tab, infotext)
        if (res === "reused") toast.success(t("Seed reused"))
        else if (res === "missing") toast.error(t("This image has no seed to reuse"))
      },
    },
    { label: t("Use these parameters"), icon: <ClipboardPaste />, disabled: !infotext || tab === "extras", run: () => infotext && tab !== "extras" && applyParameters(tab, infotext) },
  ]
  if (upscalable && tab === "txt2img") {
    secondary.push({
      label: t("Upscale with Hires. fix"),
      icon: <Sparkles />,
      disabled: !item || item.tab !== "txt2img" || Boolean(item.role) || Boolean(item.videoId),
      run: () => item && upscaleResult({ fileId: item.fileId, key: item.key }),
    })
  }

  const divider = <span aria-hidden className={cn("mx-1 h-4 w-px shrink-0", tone === "light" ? "bg-white/25" : "bg-border", collapsible && "hidden @[24rem]/actions:block")} />

  return (
    <div role="toolbar" aria-label={t("Image actions")} className={cn("flex items-center gap-0.5", className)}>
      <TooltipButton label={t("Download")} shortcut="S" className={cn(light)} disabled={disabled} onClick={() => item && downloadFile(item.fileId)}>
        <Download />
      </TooltipButton>
      <DropdownMenu>
        <DropdownMenuTrigger render={<Button variant="ghost" size="icon-sm" aria-label={t("Save")} disabled={disabled} className={cn(light)} />}>
          <Save />
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="min-w-52">
          <DropdownMenuItem onClick={() => item && void saveResults([item.fileId])}>
            <Save />
            {t("Save to the Save folder")}
          </DropdownMenuItem>
          <DropdownMenuItem
            onClick={() => {
              if (!item) return
              const siblings = item.jobId ? useSession.getState().items.filter((o) => o.jobId === item.jobId).map((o) => o.fileId) : []
              void saveResults(siblings.length > 0 ? siblings : [item.fileId], true)
            }}
          >
            <FileArchive />
            {t("Save this generation as zip")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      {divider}
      {secondary.map((a) => (
        <TooltipButton key={a.label} label={a.label} disabled={a.disabled} onClick={a.run} className={cn(light, collapsible && "hidden @[34rem]/actions:inline-flex")}>
          {a.icon}
        </TooltipButton>
      ))}
      {collapsible ? (
        <DropdownMenu>
          <DropdownMenuTrigger render={<Button variant="ghost" size="icon-sm" aria-label={t("More actions")} disabled={disabled} className={cn("@[34rem]/actions:hidden", light)} />}>
            <Ellipsis />
          </DropdownMenuTrigger>
          <DropdownMenuContent align="end" className="min-w-52">
            {secondary.map((a) => (
              <DropdownMenuItem key={a.label} disabled={a.disabled} onClick={a.run}>
                {a.icon}
                {a.label}
              </DropdownMenuItem>
            ))}
          </DropdownMenuContent>
        </DropdownMenu>
      ) : null}
      {divider}
      <DropdownMenu>
        <DropdownMenuTrigger render={<Button variant="ghost" size="sm" disabled={disabled} className={cn("gap-1 px-2", light)} />}>
          <ArrowRightLeft />
          <span className={cn(collapsible && "sr-only @[34rem]/actions:not-sr-only")}>{t("Send to")}</span>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="min-w-44">
          <DropdownMenuItem onClick={() => item && sendImage("img2img", item)}><ImagePlus />{t("img2img")}</DropdownMenuItem>
          <DropdownMenuItem onClick={() => item && sendImage("inpaint", item)}><Brush />{t("Inpaint")}</DropdownMenuItem>
          <DropdownMenuItem onClick={() => item && sendImage("extras", item)}><Sparkles />{t("Extras")}</DropdownMenuItem>
          <DropdownMenuItem
            onClick={() => {
              if (!item) return
              sendToReferenceWithFeedback([{ fileId: item.fileId, width: item.width, height: item.height }], tab === "img2img" ? "img2img" : "txt2img")
              onSent?.()
            }}
          >
            <Images />
            {t("Reference image (ImageStitch)")}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem disabled={!infotext} onClick={() => infotext && send("txt2img", { infotext })}>
            <ClipboardPaste />
            {t("txt2img (parameters)")}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      {removable ? (
        <>
          {divider}
          <TooltipButton label={t("Remove from history")} className={cn(light)} disabled={disabled} onClick={() => item && useSession.getState().remove(item.key)}>
            <Trash2 />
          </TooltipButton>
        </>
      ) : null}
    </div>
  )
}
