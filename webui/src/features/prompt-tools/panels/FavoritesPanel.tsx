/** Favorite prompts and tag snippets organized into collections, with JSON import/export. */
import { useInfiniteQuery, useQuery, useQueryClient } from "@tanstack/react-query"
import { ArrowUp, Download, FolderInput, FolderPlus, ListPlus, Pencil, Plus, Trash2, Upload } from "@/components/icons"
import { useState } from "react"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { Button, buttonVariants } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuLabel, DropdownMenuRadioGroup, DropdownMenuRadioItem, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { OptionSelect } from "@/components/ui/select"
import { readJsonFile } from "@/lib/download"
import { useFilePicker } from "@/components/use-file-picker"
import { failureText } from "@/features/errors/error-text"
import { useDebouncedValue } from "@/lib/use-debounced-value"
import { type Collection, type Favorite, type FavoriteKind, type FavoritesExport, promptToolsApi, toolKeys } from "../api"
import { appendText, notifyPromptReplaced, type PanelProps } from "./helpers"
import { InlineConfirm, InlineNameForm, PagedPanelBody, PanelAction as Action, PanelHeader, PromptRow, SearchBox } from "./panel"

const ALL = "*all"
const UNSORTED = "*unsorted"
const NO_COLLECTION = "*none"

export default function FavoritesPanel({ value, setValue, kind, disabled, close }: PanelProps) {
  const { t } = useTranslation()
  const client = useQueryClient()
  const [filter, setFilter] = useState(ALL)
  const [query, setQuery] = useState("")
  const search = useDebouncedValue(query.trim(), 250)
  const [editing, setEditing] = useState<string | null>(null)
  const [savingFavorite, setSavingFavorite] = useState(false)
  const [collectionForm, setCollectionForm] = useState<"new" | "rename" | null>(null)
  const [savingCollection, setSavingCollection] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)
  const [deletingCollection, setDeletingCollection] = useState(false)
  const ownKind: FavoriteKind = kind === "negative" ? "negative" : "prompt"

  const collections = useQuery({ queryKey: toolKeys.collections, queryFn: ({ signal }) => promptToolsApi.collections.list(signal), staleTime: 10_000 })
  const favorites = useInfiniteQuery({
    queryKey: toolKeys.favorites(filter, ownKind, search),
    queryFn: ({ pageParam, signal }) =>
      promptToolsApi.favorites.list({ collection: filter === ALL ? undefined : filter === UNSORTED ? "" : filter, kind: [ownKind, "tags"], q: search || undefined, cursor: pageParam, limit: 100 }, signal),
    initialPageParam: null as string | null,
    getNextPageParam: (page) => page.next_cursor ?? undefined,
    staleTime: 10_000,
  })
  const named: Collection[] = (collections.data ?? []).filter((c) => c.id)
  const current = named.find((c) => c.id === filter)
  const items = favorites.data?.pages.flatMap((p) => p.items) ?? []
  const filterOptions = [
    { value: ALL, label: t("All favorites") },
    { value: UNSORTED, label: t("Unsorted") },
    ...named.map((c) => ({ value: c.id!, label: `${c.name} (${c.count})` })),
  ]

  const refresh = async () => {
    await client.invalidateQueries({ queryKey: ["prompt-tools", "favorites"] })
    await client.invalidateQueries({ queryKey: toolKeys.collections })
  }

  const attempt = async (action: () => Promise<unknown>, success?: string): Promise<boolean> => {
    try {
      await action()
      await refresh()
      if (success) toast.success(success)
      return true
    } catch (err) {
      toast.error(t("Could not update the favorites"), { description: failureText(err) })
      return false
    }
  }

  const saveCollection = async (name: string) => {
    if (!name || savingCollection) return
    const mode = collectionForm
    const targetId = current?.id
    setSavingCollection(true)
    try {
      const ok = mode === "rename" && targetId
        ? await attempt(() => promptToolsApi.collections.rename(targetId, name))
        : await attempt(async () => { const c = await promptToolsApi.collections.create(name); if (c.id) setFilter(c.id) })
      if (ok) setCollectionForm(null)
    } finally {
      setSavingCollection(false)
    }
  }

  const deleteCollection = async () => {
    if (!current?.id || deletingCollection) return
    const targetId = current.id
    setDeletingCollection(true)
    try {
      const ok = await attempt(async () => {
        await promptToolsApi.collections.remove(targetId)
        setFilter(ALL)
      })
      if (ok) setConfirmDelete(false)
    } finally {
      setDeletingCollection(false)
    }
  }

  const renameFavorite = async (id: string, name: string) => {
    if (savingFavorite) return
    setSavingFavorite(true)
    try {
      const ok = await attempt(() => promptToolsApi.favorites.update(id, { name }))
      if (ok) setEditing(null)
    } finally {
      setSavingFavorite(false)
    }
  }

  const applyItem = (item: Favorite) => {
    if (item.kind === "tags") setValue(appendText(value, item.text))
    else { setValue(item.text); notifyPromptReplaced() }
    close()
  }

  const importFile = async (file: File) => {
    const data = await readJsonFile<FavoritesExport>(file)
    if (!data) {
      return void toast.error(t("Not a favorites file"), { description: t("This file is not a favorites export.") })
    }
    try {
      const { added } = await promptToolsApi.favorites.import(data)
      await refresh()
      toast.success(t("Favorites imported: {{count}}", { count: added }))
    } catch (err) {
      toast.error(t("Could not import favorites"), { description: failureText(err) })
    }
  }
  const importPicker = useFilePicker((file) => void importFile(file), { accept: "application/json,.json" })

  return (
    <div className="flex max-h-[inherit] min-h-0 flex-col">
      <PanelHeader title={t("Favorites")}>
        <a href={promptToolsApi.favorites.exportUrl()} download="prompt-favorites.json" aria-label={t("Export favorites")} title={t("Export favorites")} className={buttonVariants({ variant: "ghost", size: "icon-xs" })}>
          <Download />
        </a>
        <Action label={t("Import favorites")} onClick={importPicker.open}><Upload /></Action>
        {importPicker.input}
      </PanelHeader>

      <div className="flex flex-col gap-2 border-b px-3 py-2">
        <div className="flex items-center gap-1.5">
          {collectionForm ? (
            <InlineNameForm
              initial={collectionForm === "rename" ? (current?.name ?? "") : ""}
              label={collectionForm === "rename" ? t("Collection name") : t("New collection")}
              required
              emptyMessage={t("Enter a collection name.")}
              disabled={savingCollection}
              onCancel={() => { if (!savingCollection) setCollectionForm(null) }}
              onSave={(name) => void saveCollection(name)}
            />
          ) : confirmDelete && current ? (
            <InlineConfirm
              truncate message={t("Delete “{{name}}” and its {{count}} favorites?", { name: current.name, count: current.count })} confirmLabel={t("Delete")}
              disabled={deletingCollection}
              onCancel={() => { if (!deletingCollection) setConfirmDelete(false) }}
              onConfirm={() => void deleteCollection()}
            />
          ) : (
            <>
              <OptionSelect size="sm" options={filterOptions} value={filter} onValueChange={setFilter} aria-label={t("Collection")} className="min-w-0 flex-1" />
              <Action label={t("New collection")} onClick={() => setCollectionForm("new")}><FolderPlus /></Action>
              {current ? (
                <>
                  <Action label={t("Rename the collection")} onClick={() => setCollectionForm("rename")}><Pencil /></Action>
                  <Action label={t("Delete the collection")} onClick={() => setConfirmDelete(true)}><Trash2 /></Action>
                </>
              ) : null}
            </>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <SearchBox value={query} onChange={setQuery} placeholder={t("Search favorites")} className="flex-1" />
          <Button variant="outline" size="sm" onClick={() => void attempt(() => promptToolsApi.favorites.add({ text: value, kind: ownKind, collection_id: current?.id ?? null }), t("Saved to favorites"))} disabled={!value.trim()}>
            <Plus />{t("Save prompt")}
          </Button>
        </div>
      </div>

      <PagedPanelBody
        query={favorites} empty={!items.length} listLabel={t("Favorites")}
        emptyTitle={search ? t("No favorites match “{{query}}”", { query: search }) : t("No favorites here yet")}
        emptyDescription={search ? undefined : t("Save the current prompt, or star a tag or a history entry.")}
      >
        {items.map((item, index) => (
          <PromptRow
            key={item.id} editing={editing === item.id} disabled={disabled}
            title={item.kind === "tags" ? t("Add to the prompt") : t("Use this prompt")}
            onUse={() => applyItem(item)}
            editForm={<InlineNameForm initial={item.name} label={t("Name")} disabled={savingFavorite} onCancel={() => { if (!savingFavorite) setEditing(null) }} onSave={(name) => void renameFavorite(item.id, name)} />}
            body={
              <>
                <span className="flex items-center gap-1.5">
                  {item.name ? <span title={item.name} className="truncate text-xs font-semibold">{item.name}</span> : null}
                  {item.kind === "tags" ? <span className="rounded bg-muted px-1 text-[0.625rem] font-medium text-muted-foreground">{t("Tags")}</span> : null}
                </span>
                <span title={item.text} className="line-clamp-3 text-xs break-words whitespace-pre-wrap">{item.text}</span>
              </>
            }
            actions={
              <>
                {item.kind !== "tags" ? <Action label={t("Append to the prompt")} disabled={disabled} onClick={() => setValue(appendText(value, item.text))}><ListPlus /></Action> : null}
                {filter !== ALL && !search && index > 0 ? <Action label={t("Move up")} onClick={() => void attempt(() => promptToolsApi.favorites.update(item.id, { before: items[index - 1]!.id }))}><ArrowUp /></Action> : null}
                <Action label={t("Rename")} onClick={() => setEditing(item.id)}><Pencil /></Action>
                <DropdownMenu>
                  <DropdownMenuTrigger render={<Button variant="ghost" size="icon-xs" aria-label={t("Move to a collection")} title={t("Move to a collection")} />}><FolderInput /></DropdownMenuTrigger>
                  <DropdownMenuContent align="end" className="w-52">
                    <DropdownMenuGroup>
                      <DropdownMenuLabel>{t("Move to a collection")}</DropdownMenuLabel>
                      <DropdownMenuRadioGroup
                        value={item.collection_id ?? NO_COLLECTION}
                        onValueChange={(next: string) => {
                          const target = next === NO_COLLECTION ? null : next
                          if (target !== item.collection_id) void attempt(() => promptToolsApi.favorites.update(item.id, { collection_id: target }))
                        }}
                      >
                        <DropdownMenuRadioItem value={NO_COLLECTION}>{t("Unsorted")}</DropdownMenuRadioItem>
                        {named.map((c) => <DropdownMenuRadioItem key={c.id} value={c.id!}><span title={c.name} className="truncate">{c.name}</span></DropdownMenuRadioItem>)}
                      </DropdownMenuRadioGroup>
                    </DropdownMenuGroup>
                  </DropdownMenuContent>
                </DropdownMenu>
                <Action label={t("Delete")} onClick={() => void attempt(() => promptToolsApi.favorites.remove(item.id))}><Trash2 /></Action>
              </>
            }
          />
        ))}
      </PagedPanelBody>
    </div>
  )
}
