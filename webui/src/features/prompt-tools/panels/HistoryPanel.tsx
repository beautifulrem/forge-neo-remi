/**
 * Prompt history (recorded by the server for every queued generation):
 * search, use (replace the prompt), append, save as a favorite, name (named
 * entries are kept when the history is trimmed), delete, clear.
 */
import { useInfiniteQuery, useQueryClient } from "@tanstack/react-query"
import { alreadyGone } from "@/api/http"
import { ListPlus, Pencil, Star, Trash2 } from "@/components/icons"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { Button } from "@/components/ui/button"
import { failureText } from "@/features/errors/error-text"
import { useLocale } from "@/i18n"
import { useDebouncedValue } from "@/lib/use-debounced-value"
import { useNow } from "@/lib/use-now"
import { type HistoryItem, promptToolsApi } from "../api"
import { toolKeys } from "../queries"
import { appendText, notifyPromptReplaced, type PanelProps, timeAgo } from "./helpers"
import { InlineConfirm, InlineNameForm, PagedPanelBody, PanelAction as Action, PanelHeader, SearchBox } from "./panel"

/** A failed action's toast: what failed (`title`, translated) and the server's reason. */
function failed(title: string, error: unknown) {
  toast.error(title, { description: failureText(error) })
}

export default function HistoryPanel({ value, setValue, kind, disabled, close }: PanelProps) {
  const { t } = useTranslation()
  const locale = useLocale((state) => state.locale)
  // the entries' times ("3 minutes ago") move on while the panel stays open
  const now = useNow()
  const client = useQueryClient()
  const field = kind === "negative" ? "negative" : "prompt"
  const [query, setQuery] = useState("")
  const search = useDebouncedValue(query.trim(), 250)
  const [renamingId, setRenamingId] = useState<string | null>(null)
  // a rename on its way takes no second Enter (it sent the same request twice)
  const [savingName, setSavingName] = useState(false)
  const [confirmClear, setConfirmClear] = useState(false)

  const history = useInfiniteQuery({
    queryKey: toolKeys.history(field, search),
    queryFn: ({ pageParam, signal }) => promptToolsApi.history.list({ field, q: search || undefined, cursor: pageParam, limit: 40 }, signal),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    staleTime: 10_000,
  })
  const items = history.data?.pages.flatMap((page) => page.items) ?? []
  const refresh = () => client.invalidateQueries({ queryKey: ["prompt-tools", "history"] })
  const textOf = (item: HistoryItem) => (field === "negative" ? item.negative_prompt : item.prompt)

  const use = (item: HistoryItem) => {
    setValue(textOf(item))
    close()
    notifyPromptReplaced()
  }

  const favorite = async (item: HistoryItem) => {
    try {
      await promptToolsApi.favorites.add({ text: textOf(item), kind: field === "negative" ? "negative" : "prompt", name: item.name })
      await client.invalidateQueries({ queryKey: ["prompt-tools", "favorites"] })
      await client.invalidateQueries({ queryKey: toolKeys.collections })
      toast.success(t("Saved to favorites"))
    } catch (error) {
      failed(t("Could not save to favorites"), error)
    }
  }

  const rename = async (id: string, name: string) => {
    if (savingName) return
    setSavingName(true)
    try {
      // the list is grouped by this prompt: the name goes to every entry of the group
      await promptToolsApi.history.rename(id, name, field)
      setRenamingId(null)
      await refresh()
    } catch (error) {
      failed(t("Could not update the history"), error)
    } finally {
      setSavingName(false)
    }
  }

  const remove = async (item: HistoryItem) => {
    try {
      // an entry already gone (deleted twice before the list caught up) is deleted
      await promptToolsApi.history.remove(item.id, field).catch(alreadyGone)
      await refresh()
    } catch (error) {
      failed(t("Could not update the history"), error)
    }
  }

  const clear = async () => {
    setConfirmClear(false)
    try {
      const { removed } = await promptToolsApi.history.clear()
      await refresh()
      toast.success(t("Removed {{count}} history entries", { count: removed }))
    } catch (error) {
      failed(t("Could not clear the history"), error)
    }
  }

  return (
    <div className="flex max-h-[inherit] min-h-0 flex-col">
      <PanelHeader title={t("Prompt history")}>
        {confirmClear ? (
          <InlineConfirm
            message={t("Clear the history? Named entries are kept.")}
            confirmLabel={t("Clear")}
            onCancel={() => setConfirmClear(false)}
            onConfirm={() => void clear()}
          />
        ) : (
          <Button variant="ghost" size="xs" onClick={() => setConfirmClear(true)} disabled={items.length === 0}>
            {t("Clear")}
          </Button>
        )}
      </PanelHeader>
      <div className="border-b px-3 py-2">
        <SearchBox value={query} onChange={setQuery} placeholder={t("Search the history")} />
      </div>
      <PagedPanelBody
        query={history}
        empty={items.length === 0}
        emptyTitle={search ? t("No prompts match “{{query}}”", { query: search }) : t("No history yet")}
        emptyDescription={search ? undefined : t("The prompts of every generation are kept here.")}
        listLabel={t("Prompt history")}
      >
        {items.map((item) => (
          <li key={item.id} className="group/item px-2 py-1.5 hover:bg-muted/50 focus-within:bg-muted/50">
            {renamingId === item.id ? (
              <InlineNameForm
                initial={item.name}
                label={t("Name")}
                disabled={savingName}
                showCancel={false}
                className="flex items-center gap-1 px-1"
                onCancel={() => setRenamingId(null)}
                onSave={(name) => void rename(item.id, name)}
              />
            ) : (
              <div className="flex items-start gap-1">
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => use(item)}
                  title={t("Use this prompt")}
                  className="min-w-0 flex-1 rounded-md px-1 py-0.5 text-left outline-none focus-visible:ring-3 focus-visible:ring-focus-ring disabled:opacity-50"
                >
                  {item.name ? <span title={item.name} className="block truncate text-xs font-semibold">{item.name}</span> : null}
                  <span title={textOf(item)} className="line-clamp-3 text-xs break-words whitespace-pre-wrap">{textOf(item)}</span>
                  <span className="mt-0.5 block text-[0.625rem] text-muted-foreground">
                    {timeAgo(item.last_used, locale, now)}
                    {item.uses > 1 ? ` · ${t("{{count}} generations", { count: item.uses })}` : ""}
                    {item.tab ? ` · ${t(item.tab)}` : ""}
                  </span>
                </button>
                <div className="flex shrink-0 items-center opacity-0 transition-opacity group-hover/item:opacity-100 group-focus-within/item:opacity-100 pointer-coarse:opacity-100">
                  <Action label={t("Append to the prompt")} disabled={disabled} onClick={() => setValue(appendText(value, textOf(item)))}>
                    <ListPlus />
                  </Action>
                  <Action label={t("Save to favorites")} onClick={() => void favorite(item)}>
                    <Star />
                  </Action>
                  <Action label={t("Rename")} onClick={() => setRenamingId(item.id)}>
                    <Pencil />
                  </Action>
                  <Action label={t("Delete")} onClick={() => void remove(item)}>
                    <Trash2 />
                  </Action>
                </div>
              </div>
            )}
          </li>
        ))}
      </PagedPanelBody>
    </div>
  )
}
