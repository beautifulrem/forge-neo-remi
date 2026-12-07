/** Extension commit backup and restore view (`#/extensions?tab=backup`). */
import { useMutation, useQuery } from "@tanstack/react-query"
import { Archive, Info, Loader2, RotateCcw, Save, Trash2 } from "@/components/icons"
import { useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { queryClient } from "@/api/queries"
import { ConfirmDialogView } from "@/components/ConfirmDialogView"
import { QueryState } from "@/components/LoadFailed"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty"
import { Input } from "@/components/ui/input"
import { Skeleton } from "@/components/ui/skeleton"
import { runServerCommandAfterApply } from "@/features/server-control/server-control"
import { useScrollFade } from "@/lib/use-scroll-fade"
import { cn } from "@/lib/utils"
import { webUrl } from "@/ui/rich-text"
import { adminErrorMessage, backupDiffers, type ConfigStateDetail, extensionKeys, formatDate, stateQuery, statesQuery } from "./extensions-model"

type Repo = { commit_hash?: string | null; commit_url?: string | null; branch?: string | null; remote?: string | null; enabled?: boolean } | null | undefined

function Commit({ repo }: { repo: Repo }) {
  if (!repo?.commit_hash) return <span className="text-muted-foreground">—</span>
  const short = repo.commit_hash.slice(0, 8)
  const url = webUrl(repo.commit_url)
  return url ? <a href={url} target="_blank" rel="noreferrer noopener" className="font-mono hover:underline">{short}</a> : <span className="font-mono">{short}</span>
}

function StateDetail({ detail }: { detail: ConfigStateDetail }) {
  const { t } = useTranslation()
  const scroller = useRef<HTMLDivElement>(null)
  const fade = useScrollFade(scroller, null, "x")
  const changed = detail.items.filter((r) => backupDiffers(r.saved, r.current)).length
  const webuiDiffers = (detail.webui.saved.commit_hash || null) !== (detail.webui.current.commit_hash || null)
  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap gap-x-6 gap-y-1 text-sm">
        <span>
          {t("{{label}}: ", { label: t("WebUI") })}<Commit repo={detail.webui.saved} />
          {webuiDiffers ? <>{" → "}<Commit repo={detail.webui.current} /> <Badge variant="outline">{t("now")}</Badge></> : null}
        </span>
        <span className="text-muted-foreground">{t("{{count}} extensions differ from now", { count: changed })}</span>
      </div>
      <div ref={scroller} className="overflow-x-auto" style={fade}>
        <table className="w-full min-w-[32rem] text-left text-xs">
          <caption className="sr-only">{t("Extensions in the backup and now")}</caption>
          <thead className="bg-muted/50 text-muted-foreground">
            <tr>
              <th scope="col" className="px-3 py-2 font-medium">{t("Extension")}</th>
              <th scope="col" className="px-3 py-2 font-medium">{t("In the backup")}</th>
              <th scope="col" className="px-3 py-2 font-medium">{t("Now")}</th>
            </tr>
          </thead>
          <tbody>
            {detail.items.map((row) => (
              <tr key={row.name} className={cn("border-t", backupDiffers(row.saved, row.current) && "bg-primary/[0.05]")}>
                <th scope="row" className="px-3 py-1.5 font-medium">
                  {row.name}{row.builtin ? <span className="ml-1.5 font-normal text-muted-foreground">{t("built-in")}</span> : null}
                </th>
                {[row.saved, row.current].map((repo, i) => (
                  <td key={i} className="px-3 py-1.5">
                    {repo ? (
                      <span className="flex flex-wrap items-center gap-1.5">
                        <Commit repo={repo} />
                        {repo.branch ? <span className="text-muted-foreground">{repo.branch}</span> : null}
                        {repo.enabled === false ? <Badge variant="outline" className="h-4 px-1 text-[0.625rem]">{t("disabled")}</Badge> : null}
                      </span>
                    ) : (
                      <span className="text-muted-foreground">{i === 0 ? t("not in the backup") : t("not installed")}</span>
                    )}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export function BackupView({ access }: { access: boolean }) {
  const { t, i18n } = useTranslation()
  const states = useQuery(statesQuery)
  const [selected, setSelected] = useState<string | null>(null)
  const [name, setName] = useState("")
  const [confirm, setConfirm] = useState<"restore" | "delete" | null>(null)
  const current = selected ?? states.data?.[0]?.id ?? null
  const detail = useQuery({ ...stateQuery(current ?? ""), enabled: current !== null })

  const save = useMutation({
    mutationFn: () => api.extensions.states.save(name.trim()),
    onSuccess: (info) => { setName(""); setSelected(info.id); toast.success(t("Backup saved")); void queryClient.invalidateQueries({ queryKey: extensionKeys.states }) },
    onError: (err) => toast.error(t("Could not save the backup"), { description: adminErrorMessage(err, t) }),
  })
  const remove = useMutation({
    mutationFn: (id: string) => api.extensions.states.remove(id),
    onSuccess: () => { setConfirm(null); setSelected(null); toast.success(t("Backup deleted")); void queryClient.invalidateQueries({ queryKey: extensionKeys.states }) },
    onError: (err) => toast.error(t("Could not delete the backup"), { description: adminErrorMessage(err, t) }),
  })
  const restore = useMutation({
    mutationFn: (id: string) => api.extensions.states.restore(id),
    onSuccess: () => { setConfirm(null); runServerCommandAfterApply("reload") },
    onError: (err) => toast.error(t("Could not restore the backup"), { description: adminErrorMessage(err, t) }),
  })

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-[18rem_1fr]">
      <div className="flex flex-col gap-3">
        <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); save.mutate() }}>
          <Input value={name} onChange={(e) => setName(e.target.value)} placeholder={t("Backup name")} aria-label={t("Backup name")} disabled={!access} maxLength={100} />
          <Button type="submit" disabled={!access || save.isPending} className="shrink-0">
            {save.isPending ? <Loader2 className="animate-spin" aria-hidden /> : <Save aria-hidden />}{t("Back up")}
          </Button>
        </form>
        <QueryState query={states} message={(err) => adminErrorMessage(err, t)} loading={<Skeleton className="h-40 w-full" />}>
          {() =>
            !states.data?.length ? (
              <p className="text-sm text-muted-foreground">{t("No backups yet. One is made before every update.")}</p>
            ) : (
              <ul role="listbox" aria-label={t("Backups")} className="flex max-h-[60dvh] flex-col gap-0.5 overflow-y-auto rounded-md bg-card p-1">
                {states.data.map((state, index) => (
                  <li
                    key={state.id} role="option" aria-selected={state.id === current} tabIndex={state.id === current ? 0 : -1}
                    onClick={() => setSelected(state.id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); return setSelected(state.id) }
                      const last = states.data.length - 1
                      const target = { ArrowDown: Math.min(last, index + 1), ArrowUp: Math.max(0, index - 1), Home: 0, End: last }[e.key]
                      if (target === undefined) return
                      e.preventDefault()
                      setSelected(states.data[target]!.id)
                      e.currentTarget.parentElement?.querySelectorAll<HTMLElement>("[role=option]")?.[target]?.focus()
                    }}
                    className="cursor-default rounded-sm px-3 py-2 outline-none hover:bg-muted/60 focus-visible:ring-3 focus-visible:ring-focus-ring aria-selected:bg-accent aria-selected:inset-ring aria-selected:inset-ring-muted-foreground"
                  >
                    <p className="truncate text-sm font-medium" title={state.name}>{state.name}</p>
                    <p className="text-xs text-muted-foreground tabular-nums">
                      {state.created_at ? new Date(state.created_at).toLocaleString(i18n.language) : ""} · {t("Extensions: {{count}}", { count: state.extensions })}
                    </p>
                  </li>
                ))}
              </ul>
            )
          }
        </QueryState>
      </div>
      <div className="min-w-0">
        {current === null ? (
          <Empty>
            <EmptyHeader>
              <EmptyMedia variant="icon"><Archive aria-hidden /></EmptyMedia>
              <EmptyTitle>{t("Backups")}</EmptyTitle>
              <EmptyDescription>{t("A backup records the commit of every extension, so a bad update can be undone.")}</EmptyDescription>
            </EmptyHeader>
          </Empty>
        ) : (
          <QueryState query={detail} message={(err) => adminErrorMessage(err, t)} loading={<Skeleton className="h-64 w-full" />}>
            {() =>
              detail.data ? (
                <div className="flex flex-col gap-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <div className="min-w-0 flex-1">
                      <h2 className="truncate text-[0.9375rem] font-semibold" title={detail.data.name}>{detail.data.name}</h2>
                      <p className="text-xs text-muted-foreground">{formatDate(detail.data.created_at, i18n.language)}</p>
                    </div>
                    <Button variant="secondary" disabled={!access} onClick={() => setConfirm("restore")}><RotateCcw aria-hidden />{t("Restore extensions")}</Button>
                    <Button variant="ghost" size="icon" aria-label={t("Delete this backup")} disabled={!access || remove.isPending} onClick={() => setConfirm("delete")}><Trash2 /></Button>
                  </div>
                  <StateDetail detail={detail.data} />
                  <p className="flex items-start gap-2 text-xs text-muted-foreground">
                    <Info className="mt-0.5 size-3.5 shrink-0" aria-hidden />
                    {t("The WebUI commit is shown for reference: restoring never resets the WebUI itself. Update it with git from its folder.")}
                  </p>
                </div>
              ) : <Skeleton className="h-64 w-full" />
            }
          </QueryState>
        )}
      </div>
      <ConfirmDialogView
        open={confirm === "restore"} onOpenChange={(o) => !o && setConfirm(null)}
        title={t("Restore the extensions of this backup?")}
        description={t("Every extension is reset to its recorded commit, and those not in the backup are disabled. The UI reloads to apply it.")}
        confirmLabel={t("Restore extensions")} disabled={current === null} pending={restore.isPending} onConfirm={() => current && restore.mutate(current)}
      />
      <ConfirmDialogView
        open={confirm === "delete"} onOpenChange={(o) => !o && setConfirm(null)}
        title={t("Delete this backup?")} description={t("“{{name}}” is deleted. This cannot be undone.", { name: detail.data?.name ?? "" })}
        confirmLabel={t("Delete")} destructive disabled={current === null} pending={remove.isPending} onConfirm={() => current && remove.mutate(current)}
      />
    </div>
  )
}
