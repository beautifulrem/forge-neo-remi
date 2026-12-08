/** Settings → System info: sysinfo report summary + collapsible sections, download, copy, and file integrity check. */
import { useMutation, useQuery } from "@tanstack/react-query"
import { Check, Copy, Download, FileCheck2, Loader2, X } from "@/components/icons"
import { useId, useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { QueryState, SkeletonRows } from "@/components/LoadFailed"
import { Badge } from "@/components/ui/badge"
import { Button, buttonVariants } from "@/components/ui/button"
import { errorText } from "@/features/errors/error-text"
import { copyWithToast } from "@/features/gallery/files"
import { cn } from "@/lib/utils"
import { CollapsiblePanel, panelClass } from "@/ui/layout/panel"

const SUMMARY_KEYS = ["Platform", "Python", "Version", "Git status", "Script path", "Data path", "Extensions dir"]
const formatValue = (v: unknown) => (typeof v === "string" ? v : (JSON.stringify(v, null, 2) ?? String(v)))
const sizeHint = (v: unknown) => (Array.isArray(v) ? String(v.length) : v && typeof v === "object" ? String(Object.keys(v).length) : null)

function Section({ name, value }: { name: string; value: unknown }) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  return (
    <CollapsiblePanel title={t(name)} meta={sizeHint(value)} open={open} onOpenChange={setOpen}>
      {open ? <pre className="max-h-96 overflow-auto pt-2 pb-1 font-mono text-xs leading-relaxed whitespace-pre-wrap break-all">{formatValue(value)}</pre> : null}
    </CollapsiblePanel>
  )
}

export function SysinfoView() {
  const { t, i18n } = useTranslation()
  const id = useId()
  const info = useQuery({ queryKey: ["sysinfo"], queryFn: ({ signal }) => api.system.sysinfo(signal), staleTime: 60_000 })
  const check = useMutation({ mutationFn: async (file: File) => api.system.checkSysinfo(await file.text()) })
  const data = info.data
  const summary = data ? SUMMARY_KEYS.filter((k) => k in data && typeof data[k] !== "object") : []
  const sections = data ? Object.keys(data).filter((k) => !summary.includes(k) && k !== "Checksum") : []

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-4 px-4 py-6 sm:px-6">
      <header className="flex flex-wrap items-end gap-3">
        <div className="min-w-0 flex-1">
          <h1 className="font-heading text-xl font-semibold tracking-tight">{t("System info")}</h1>
          <p className="text-sm text-muted-foreground">{t("Attach the downloaded file when you report a problem.")}</p>
        </div>
        <a href={api.system.sysinfoDownloadUrl()} download className={buttonVariants({ size: "sm" })}><Download aria-hidden />{t("Download")}</a>
        <Button variant="outline" size="sm" disabled={!data} onClick={() => data && void copyWithToast(JSON.stringify(data, null, 4), t("Copied to the clipboard"), t("Could not copy to the clipboard"))}>
          <Copy aria-hidden />{t("Copy")}
        </Button>
      </header>
      <div className="flex flex-wrap items-center gap-2">
        <label htmlFor={id} className={cn(buttonVariants({ variant: "outline", size: "sm" }), "cursor-pointer focus-within:ring-3 focus-within:ring-focus-ring")}>
          {check.isPending ? <Loader2 className="animate-spin" aria-hidden /> : <FileCheck2 aria-hidden />}{t("Check a sysinfo file")}
          <input id={id} type="file" accept=".json,.txt,application/json,text/plain" className="sr-only" onChange={(e) => { const f = e.target.files?.[0]; e.target.value = ""; if (f) check.mutate(f) }} />
        </label>
        <span aria-live="polite">
          {check.data ? (
            check.data.valid
              ? <Badge variant="secondary" className="gap-1"><Check aria-hidden />{t("Valid: the file was not modified")}</Badge>
              : <Badge variant="destructive" className="gap-1"><X aria-hidden />{t("Invalid: the file was modified or is not a sysinfo file")}</Badge>
          ) : check.error ? <span className="text-sm text-destructive">{errorText(check.error, {}, i18n.language)}</span> : null}
        </span>
      </div>
      <QueryState query={info} loading={<SkeletonRows count={6} rowClassName="h-9 w-full" />}>
        {() => (
          <>
            <dl className={cn("grid gap-x-4 gap-y-2 text-sm sm:grid-cols-[max-content_1fr]", panelClass(0))}>
              {summary.map((k) => (
                <div key={k} className="contents">
                  <dt className="text-muted-foreground">{t(k)}</dt>
                  <dd className="min-w-0 font-mono text-xs break-all sm:pt-0.5">{formatValue(data?.[k])}</dd>
                </div>
              ))}
            </dl>
            <div className="flex flex-col gap-3">{sections.map((k) => <Section key={k} name={k} value={data?.[k]} />)}</div>
          </>
        )}
      </QueryState>
    </div>
  )
}
