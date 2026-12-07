/** Settings → Licenses: WebUI AGPL v3 notice, third-party notices link, and expandable upstream license texts. */
import { useQuery } from "@tanstack/react-query"
import { ChevronRight, ExternalLink } from "@/components/icons"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { request, ROOT } from "@/api/http"
import { useLoadFailure } from "@/api/load-failure"
import { useSession } from "@/api/session"
import { LoadFailed, QueryState, SkeletonRows } from "@/components/LoadFailed"
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from "@/components/ui/collapsible"
import { Skeleton } from "@/components/ui/skeleton"
import { cn } from "@/lib/utils"
import { panelClass, panelTitleClass } from "@/ui/layout/panel"

type Entry = { id: string; name: string; url?: string | null; description?: string; license_url?: string | null }

function LicenseText({ url }: { url: string }) {
  const { t } = useTranslation()
  const text = useQuery({
    queryKey: ["license", url],
    queryFn: async ({ signal }) => {
      const res = await request(url, { signal, credentials: "omit", referrerPolicy: "no-referrer" })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      return res.text()
    },
    staleTime: Infinity,
    retry: 1,
  })
  const failure = useLoadFailure(text)
  if (failure) {
    return (
      <LoadFailed error={failure.error} retrying={failure.retrying} message={t("Could not load the license text.")} onRetry={() => void text.refetch()} className="pt-1 pb-0">
        <a href={url} target="_blank" rel="noreferrer noopener" className="text-primary underline-offset-2 hover:underline">{t("Open it on the web")}</a>
      </LoadFailed>
    )
  }
  if (text.data === undefined) return <Skeleton className="mt-1 h-24" />
  return <pre className="mt-1 max-h-96 overflow-auto rounded-md bg-muted/50 px-3 py-2 font-mono text-xs leading-relaxed whitespace-pre-wrap">{text.data}</pre>
}

function LicenseEntry({ entry, depth }: { entry: Entry; depth: number }) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  const roomy = Boolean(entry.description) || !entry.license_url
  return (
    <li className={cn("flex flex-col gap-1", panelClass(depth))}>
      <div className="min-w-0 flex-1">
        <p className={panelTitleClass(depth)}>
          {entry.url ? (
            <a href={entry.url} target="_blank" rel="noreferrer noopener" className={cn("relative inline-flex items-center gap-1 underline-offset-2 after:absolute after:inset-x-0 after:-top-2.5 hover:underline", roomy ? "after:-bottom-2.5" : "after:-bottom-0.5")}>
              {entry.name}<ExternalLink className="size-3 text-muted-foreground" aria-hidden />
            </a>
          ) : entry.name}
        </p>
        {entry.description ? <p className="text-xs text-muted-foreground">{t(entry.description)}</p> : null}
      </div>
      {entry.license_url ? (
        <Collapsible open={open} onOpenChange={setOpen}>
          <CollapsibleTrigger className={cn("relative flex w-fit items-center gap-1.5 rounded-sm py-0.5 text-left after:absolute after:-inset-x-2 after:-bottom-2.5 text-xs text-muted-foreground outline-none hover:text-foreground focus-visible:ring-3 focus-visible:ring-focus-ring", entry.description || !entry.url ? "after:-top-2.5" : "after:-top-0.5")}>
            <ChevronRight className={cn("size-3.5 transition-transform", open && "rotate-90")} aria-hidden />
            {open ? t("Hide license") : t("Show license")}
          </CollapsibleTrigger>
          <CollapsibleContent>{open ? <LicenseText url={entry.license_url} /> : null}</CollapsibleContent>
        </Collapsible>
      ) : null}
    </li>
  )
}

export function LicensesView() {
  const { t } = useTranslation()
  const source = useSession((s) => s.source)
  const licenses = useQuery({ queryKey: ["licenses"], queryFn: ({ signal }) => api.system.licenses(signal), staleTime: Infinity })
  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-5 px-4 py-6 sm:px-6">
      <header>
        <h1 className="font-heading text-xl font-semibold tracking-tight">{t("Licenses")}</h1>
        <p className="text-sm text-muted-foreground">
          {t("This WebUI is free software under the GNU Affero General Public License v3.0.")}
          {source ? <>{" "}<a href={source} target="_blank" rel="noreferrer noopener" className="relative inline-flex items-center gap-1 text-foreground underline-offset-2 after:absolute after:inset-x-0 after:-inset-y-2.5 hover:underline">{t("Source code")}<ExternalLink className="size-3 text-muted-foreground" aria-hidden /></a></> : null}
        </p>
        <p className="text-sm text-muted-foreground">{t("Code from these projects is used or adapted in this WebUI.")}</p>
        <p className="mt-1 text-sm">
          <a href={`${ROOT}/THIRD-PARTY-NOTICES.txt`} target="_blank" rel="noreferrer noopener" className="relative inline-flex items-center gap-1 underline-offset-2 after:absolute after:inset-x-0 after:-inset-y-2.5 hover:underline">
            {t("Web interface libraries and their licenses")}<ExternalLink className="size-3 text-muted-foreground" aria-hidden />
          </a>
        </p>
      </header>
      <QueryState query={licenses} loading={<SkeletonRows count={5} />}>
        {() =>
          licenses.data?.groups.map((group) => (
            <section key={group.title} aria-label={t(group.title)} className={cn("flex flex-col gap-2.5", group.title && panelClass(0))}>
              {group.title ? <h2 className={panelTitleClass(0)}>{t(group.title)}</h2> : null}
              <ul className="flex flex-col gap-2.5">
                {group.items.map((entry) => <LicenseEntry key={entry.id} entry={entry} depth={group.title ? 1 : 0} />)}
              </ul>
            </section>
          ))
        }
      </QueryState>
    </div>
  )
}
