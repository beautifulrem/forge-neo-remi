/** Prompt history popover: search, replace/append, favorite, rename, delete, clear unnamed. */
import { useInfiniteQuery, useQueryClient } from "@tanstack/react-query"
import { ListPlus, Pencil, Star, Trash2 } from "@/components/icons"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { alreadyGone } from "@/api/http"
import { Button } from "@/components/ui/button"
import { failureText } from "@/features/errors/error-text"
import { useLocale } from "@/i18n"
import { useDebouncedValue } from "@/lib/use-debounced-value"
import { useNow } from "@/lib/use-now"
import { type HistoryItem, promptToolsApi, toolKeys } from "../api"
import { appendText, notifyPromptReplaced, type PanelProps, timeAgo } from "./helpers"
import { InlineConfirm, InlineNameForm, PagedPanelBody, PanelAction as Action, PanelHeader, PromptRow, SearchBox } from "./panel"

export default function HistoryPanel({ value, setValue, kind, disabled, close }: PanelProps) {
  const { t } = useTranslation()
  const locale = useLocale((s) => s.locale)
  const now = useNow()
  const client = useQueryClient()
  const field = kind === "negative" ? "negative" : "prompt"
  const [query, setQuery] = useState("")
  const search = useDebouncedValue(query.trim(), 250)
  const [renamingId, setRenamingId] = useState<string | null>(null)
  const [savingName, setSavingName] = useState(false)
  const [confirmClear, setConfirmClear] = useState(false)

  const history = useInfiniteQuery({
    queryKey: toolKeys.history(field, search),
    queryFn: ({ pageParam, signal }) => promptToolsApi.history.list({ field, q: search || undefined, cursor: pageParam, limit: 40 }, signal),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    staleTime: 10_000,
  })
  const items = history.data?.pages.flatMap((p) => p.items) ?? []
  const refresh = () => client.invalidateQueries({ queryKey: ["prompt-tools", "history"] })
  const textOf = (item: HistoryItem) => (field === "negative" ? item.negative_prompt : item.prompt)
  const fail = (title: string, err: unknown) => toast.error(title, { description: failureText(err) })

  const favorite = async (item: HistoryItem) => {
    try {
      await promptToolsApi.favorites.add({ text: textOf(item), kind: field === "negative" ? "negative" : "prompt", name: item.name })
      await client.invalidateQueries({ queryKey: ["prompt-tools", "favorites"] })
      await client.invalidateQueries({ queryKey: toolKeys.collections })
      toast.success(t("Saved to favorites"))
    } catch (err) { fail(t("Could not save to favorites"), err) }
  }

  const rename = async (id: string, name: string) => {
    if (savingName) return
    setSavingName(true)
    try {
      await promptToolsApi.history.rename(id, name, field)
      setRenamingId(null)
      await refresh()
    } catch (err) { fail(t("Could not update the history"), err) } finally { setSavingName(false) }
  }

  const remove = async (item: HistoryItem) => {
    try {
      await promptToolsApi.history.remove(item.id, field).catch(alreadyGone)
      await refresh()
    } catch (err) { fail(t("Could not update the history"), err) }
  }

  const clear = async () => {
    setConfirmClear(false)
    try {
      const { removed } = await promptToolsApi.history.clear()
      await refresh()
      toast.success(t("Removed {{count}} history entries", { count: removed }))
    } catch (err) { fail(t("Could not clear the history"), err) }
  }

  return (
    <div className="flex max-h-[inherit] min-h-0 flex-col">
      <PanelHeader title={t("Prompt history")}>
        {confirmClear ? (
          <InlineConfirm message={t("Clear the history? Named entries are kept.")} confirmLabel={t("Clear")} onCancel={() => setConfirmClear(false)} onConfirm={() => void clear()} />
        ) : (
          <Button variant="ghost" size="xs" onClick={() => setConfirmClear(true)} disabled={!items.length}>{t("Clear")}</Button>
        )}
      </PanelHeader>
      <div className="border-b px-3 py-2">
        <SearchBox value={query} onChange={setQuery} placeholder={t("Search the history")} />
      </div>
      <PagedPanelBody
        query={history} empty={!items.length} listLabel={t("Prompt history")}
        emptyTitle={search ? t("No prompts match “{{query}}”", { query: search }) : t("No history yet")}
        emptyDescription={search ? undefined : t("The prompts of every generation are kept here.")}
      >
        {items.map((item) => (
          <PromptRow
            key={item.id} editing={renamingId === item.id} disabled={disabled} title={t("Use this prompt")}
            onUse={() => { setValue(textOf(item)); close(); notifyPromptReplaced() }}
            editForm={<InlineNameForm initial={item.name} label={t("Name")} disabled={savingName} showCancel={false} className="flex items-center gap-1 px-1" onCancel={() => setRenamingId(null)} onSave={(name) => void rename(item.id, name)} />}
            body={
              <>
                {item.name ? <span title={item.name} className="block truncate text-xs font-semibold">{item.name}</span> : null}
                <span title={textOf(item)} className="line-clamp-3 text-xs break-words whitespace-pre-wrap">{textOf(item)}</span>
                <span className="mt-0.5 block text-[0.625rem] text-muted-foreground">
                  {timeAgo(item.last_used, locale, now)}
                  {item.uses > 1 ? ` · ${t("{{count}} generations", { count: item.uses })}` : ""}
                  {item.tab ? ` · ${t(item.tab)}` : ""}
                </span>
              </>
            }
            actions={
              <>
                <Action label={t("Append to the prompt")} disabled={disabled} onClick={() => setValue(appendText(value, textOf(item)))}><ListPlus /></Action>
                <Action label={t("Save to favorites")} onClick={() => void favorite(item)}><Star /></Action>
                <Action label={t("Rename")} onClick={() => setRenamingId(item.id)}><Pencil /></Action>
                <Action label={t("Delete")} onClick={() => void remove(item)}><Trash2 /></Action>
              </>
            }
          />
        ))}
      </PagedPanelBody>
    </div>
  )
}
