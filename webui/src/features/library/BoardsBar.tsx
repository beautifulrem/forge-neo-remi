/** Gallery Boards hairline tab-strip, inline image count readout, and board assignment popover. */
import { useQuery } from "@tanstack/react-query"
import { type ReactNode, useEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { useLoadFailure } from "@/api/load-failure"
import { ConfirmDialogView } from "@/components/ConfirmDialogView"
import { FadeStrip } from "@/components/FadeStrip"
import { useFocusAfterRetry } from "@/components/focus-after-retry"
import { Check, Ellipsis, Folder, FolderPlus, Images, Pencil, Plus, Trash2, X } from "@/components/icons"
import { LoadFailed } from "@/components/LoadFailed"
import { NamePopover } from "@/components/NamePopover"
import { AlertDialog, AlertDialogAction, AlertDialogCancel, AlertDialogContent, AlertDialogFooter, AlertDialogHeader, AlertDialogTitle } from "@/components/ui/alert-dialog"
import { Button } from "@/components/ui/button"
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuSeparator, DropdownMenuTrigger } from "@/components/ui/dropdown-menu"
import { Input } from "@/components/ui/input"
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover"
import { errorText } from "@/features/errors/error-text"
import { ON_BACKDROP } from "@/features/lightbox/tone"
import { sendToReferenceWithFeedback } from "@/features/send-to/result-actions"
import type { SendItem } from "@/features/send-to/send-to"
import { rovingIndex } from "@/lib/keyboard"
import { useActionMutation } from "@/lib/use-action-mutation"
import { cn } from "@/lib/utils"
import { refreshGallery } from "./cache"
import { activeFilters, useGalleryView } from "./filters"
import { type Board, boardsQuery, galleryFacetsQuery, refreshBoards } from "./queries"

const TAB_CLS = (active: boolean) =>
  cn(
    "relative inline-flex h-8 items-center gap-1.5 px-2 text-xs transition-colors outline-none focus-visible:ring-3 focus-visible:ring-focus-ring",
    active ? "font-medium text-foreground after:absolute after:inset-x-0.5 after:bottom-0 after:h-0.5 after:bg-primary" : "text-muted-foreground hover:text-foreground",
  )

export function BoardsBar({ activeItems, count, total, failed = false }: { activeItems: readonly SendItem[]; count?: number; total?: number | null; failed?: boolean }) {
  const { t, i18n } = useTranslation()
  const view = useGalleryView()
  const { boardId, set: setView } = view
  const boardsList = useQuery(boardsQuery)
  const boardsFailure = useLoadFailure(boardsList)
  const focusAfterRetry = useFocusAfterRetry<HTMLButtonElement>(boardsFailure?.retrying ?? false)
  const boards = boardsList.data ?? []
  const facets = useQuery({ ...galleryFacetsQuery, enabled: count !== undefined })

  const [createOpen, setCreateOpen] = useState(false)
  const [newName, setNewName] = useState("")
  const [renaming, setRenaming] = useState<Board | null>(null)
  const [renameText, setRenameText] = useState("")
  const renameRef = useRef<HTMLInputElement>(null)
  const [deleting, setDeleting] = useState<Board | null>(null)

  const activeBoard = boardId ? (boards.find((b) => b.id === boardId) ?? null) : null
  const boardGone = Boolean(boardId) && boardsList.isSuccess && !boardsList.isFetching && activeBoard === null
  useEffect(() => {
    if (boardGone) setView({ boardId: null })
  }, [boardGone, setView])
  const filtered = activeFilters(view)
  const showCount = count !== undefined && !failed
  const dupMap = { 409: t("A board with this name already exists.") }

  const create = useActionMutation({
    mutationFn: (name: string) => api.boards.create({ name }),
    onSuccess: (board) => { refreshBoards(); setNewName(""); setCreateOpen(false); setView({ boardId: board.id }) },
    success: t("Board created"),
    error: t("Could not create board"),
    errorMap: dupMap,
  })
  const rename = useActionMutation({
    mutationFn: ({ id, name }: { id: string; name: string }) => api.boards.update(id, { name }),
    onSuccess: () => { refreshBoards(); setRenaming(null) },
    success: t("Board renamed"),
    error: t("Could not rename board"),
    errorMap: dupMap,
  })
  const remove = useActionMutation({
    mutationFn: (id: string) => api.boards.delete(id),
    onSuccess: (_data, id) => { if (boardId === id) setView({ boardId: null }); refreshBoards(); refreshGallery(); setDeleting(null) },
    success: t("Board deleted"),
    error: t("Could not delete board"),
  })

  const tabRefs = useRef<(HTMLButtonElement | null)[]>([])
  const tabIds = [null, ...boards.map((b) => b.id)]
  const onTabKeyDown = (index: number, e: React.KeyboardEvent) => {
    const next = rovingIndex(e.key, index, tabIds.length, "horizontal", true)
    if (next === null) return
    e.preventDefault()
    tabRefs.current[next]?.focus()
    setView({ boardId: tabIds[next] ?? null })
  }

  return (
    <div className="flex h-8 items-center gap-2 border-b border-border bg-background px-3">
      <FadeStrip role="tablist" aria-label={t("Boards")} className="-mx-1 flex min-w-0 flex-1 items-stretch gap-1 px-1 *:shrink-0">
        <button
          ref={(el) => { tabRefs.current[0] = el }}
          type="button"
          role="tab"
          tabIndex={boardId === null ? 0 : -1}
          aria-selected={boardId === null}
          onClick={() => setView({ boardId: null })}
          onKeyDown={(e) => onTabKeyDown(0, e)}
          className={TAB_CLS(boardId === null)}
        >
          {t("All boards")}
        </button>
        {boards.map((board, index) => {
          const selected = boardId === board.id
          return (
            <button
              ref={(el) => { tabRefs.current[index + 1] = el }}
              key={board.id}
              type="button"
              role="tab"
              tabIndex={selected ? 0 : -1}
              aria-selected={selected}
              title={board.description || board.name}
              onClick={() => setView({ boardId: selected ? null : board.id })}
              onKeyDown={(e) => onTabKeyDown(index + 1, e)}
              className={cn(TAB_CLS(selected), "max-w-48")}
            >
              <span title={board.name} className="truncate">{board.name}</span>
              <span className="font-mono text-[0.6875rem] text-muted-foreground tabular-nums">{board.item_count}</span>
            </button>
          )
        })}
        {boardsFailure ? (
          <button
            ref={focusAfterRetry}
            type="button"
            title={errorText(boardsFailure.error, {}, i18n.language)}
            aria-disabled={boardsFailure.retrying || undefined}
            onClick={() => !boardsFailure.retrying && void boardsList.refetch()}
            className="inline-flex h-8 items-center gap-1 px-2 text-xs text-destructive outline-none hover:underline focus-visible:ring-3 focus-visible:ring-focus-ring"
          >
            {t("Could not load boards. Retry")}
          </button>
        ) : null}
      </FadeStrip>

      <div className="flex shrink-0 items-center gap-1.5">
        {showCount || view.q ? (
          <>
            <p className="hidden items-center gap-1.5 font-mono text-xs text-muted-foreground tabular-nums sm:flex" aria-live="polite">
              {showCount ? (
                <>
                  {total === null || total === undefined
                    ? t("Loading…")
                    : filtered > 0
                      ? t("{{count}} of {{total}} match", { count: total, total: facets.data?.total ?? total })
                      : t("Images: {{count}}", { count: total })}
                  {total != null && count < total ? <span className="hidden lg:inline">· {t("{{count}} loaded", { count })}</span> : null}
                </>
              ) : null}
              {view.q ? (
                <button type="button" className="inline-flex items-center gap-0.5 rounded-sm px-1 font-sans hover:bg-muted" onClick={() => setView({ q: "" })}>
                  “{view.q}” <X className="size-3" aria-label={t("Clear search")} />
                </button>
              ) : null}
            </p>
            <span className="hidden h-3.5 w-px bg-border sm:block" aria-hidden />
          </>
        ) : null}

        <NamePopover
          open={createOpen}
          onOpenChange={setCreateOpen}
          align="end"
          ariaLabel={t("New board")}
          fieldLabel={t("Board name")}
          placeholder={t("Board name")}
          value={newName}
          onValueChange={setNewName}
          submitLabel={t("Create board")}
          submitDisabled={!newName.trim() || create.isPending}
          onSubmit={() => {
            const name = newName.trim()
            if (name && !create.isPending) create.mutate(name)
          }}
          inputClassName="h-7 text-[0.8rem]"
          trigger={
            <Button variant="ghost" size="sm" aria-label={t("New board")} title={t("New board")} className="h-7 gap-1 px-2 text-xs text-muted-foreground hover:text-foreground">
              <Plus className="size-3.5" aria-hidden />
              <span className="hidden sm:inline">{t("New board")}</span>
            </Button>
          }
        />

        {activeBoard ? (
          <>
            <Button
              variant="outline"
              size="sm"
              className="h-7 gap-1.5 px-2 text-xs"
              disabled={activeItems.length === 0}
              aria-label={t("Send board to Reference Images")}
              title={t("Send board to Reference Images")}
              onClick={() => sendToReferenceWithFeedback(activeItems)}
            >
              <Images className="size-3.5" aria-hidden />
              <span className="hidden md:inline">{t("Send board to Reference Images")}</span>
            </Button>
            <DropdownMenu>
              <DropdownMenuTrigger render={<Button variant="ghost" size="icon-sm" className="size-7" aria-label={t("Board actions")} />}>
                <Ellipsis />
              </DropdownMenuTrigger>
              <DropdownMenuContent align="end" className="min-w-44">
                <DropdownMenuItem onClick={() => { setRenaming(activeBoard); setRenameText(activeBoard.name) }}>
                  <Pencil />{t("Rename board")}
                </DropdownMenuItem>
                <DropdownMenuSeparator />
                <DropdownMenuItem variant="destructive" onClick={() => setDeleting(activeBoard)}>
                  <Trash2 />{t("Delete board")}
                </DropdownMenuItem>
              </DropdownMenuContent>
            </DropdownMenu>
          </>
        ) : null}
      </div>

      <AlertDialog open={renaming !== null} onOpenChange={(open) => !open && setRenaming(null)}>
        <AlertDialogContent initialFocus={renameRef}>
          <AlertDialogHeader><AlertDialogTitle>{t("Rename board")}</AlertDialogTitle></AlertDialogHeader>
          <form
            onSubmit={(e) => {
              e.preventDefault()
              const name = renameText.trim()
              if (renaming && name && !rename.isPending) rename.mutate({ id: renaming.id, name })
            }}
            className="flex flex-col gap-3"
          >
            <Input value={renameText} onChange={(e) => setRenameText(e.target.value)} aria-label={t("Board name")} ref={renameRef} />
            <AlertDialogFooter>
              <AlertDialogCancel>{t("Cancel")}</AlertDialogCancel>
              <AlertDialogAction type="submit" disabled={!renameText.trim() || rename.isPending}>{t("Save")}</AlertDialogAction>
            </AlertDialogFooter>
          </form>
        </AlertDialogContent>
      </AlertDialog>

      <ConfirmDialogView
        open={deleting !== null}
        onOpenChange={(open) => !open && setDeleting(null)}
        title={t("Delete board “{{name}}”?", { name: deleting?.name ?? "" })}
        description={t("Images stay in the gallery; only the board grouping is removed.")}
        confirmLabel={t("Delete")}
        destructive
        disabled={remove.isPending}
        onConfirm={() => deleting && remove.mutate(deleting.id)}
      />
    </div>
  )
}

export function AssignBoardPopover({ fileIds, activeBoardId, trigger, tone = "default" }: { fileIds: readonly string[]; activeBoardId?: string | null; trigger?: ReactNode; tone?: "light" | "default" }) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  const [quickName, setQuickName] = useState("")
  const boardsList = useQuery(boardsQuery)
  const boardsFailure = useLoadFailure(boardsList)
  const boards = boardsList.data ?? []

  const mutateItems = useActionMutation({
    mutationFn: async ({ board, ids, remove }: { board: Board; ids: readonly string[]; remove?: boolean }) => {
      await (remove ? api.boards.removeItems : api.boards.addItems)(board.id, ids)
      return { board, remove, count: ids.length }
    },
    onSuccess: () => { refreshBoards(); refreshGallery(); setOpen(false) },
    success: ({ board, remove, count }) => remove ? t("Removed from “{{name}}”", { name: board.name }) : t("Added {{count}} images to “{{name}}”", { count, name: board.name }),
    error: t("Could not update board items"),
  })

  const createAndAssign = useActionMutation({
    mutationFn: async ({ name, ids }: { name: string; ids: readonly string[] }) => {
      const board = await api.boards.create({ name })
      await api.boards.addItems(board.id, ids)
      return { board, count: ids.length }
    },
    onSuccess: () => { refreshBoards(); refreshGallery(); setQuickName(""); setOpen(false) },
    success: ({ board, count }) => t("Added {{count}} images to “{{name}}”", { count, name: board.name }),
    error: t("Could not create board"),
    errorMap: { 409: t("A board with this name already exists.") },
  })

  const activeBoard = activeBoardId ? (boards.find((b) => b.id === activeBoardId) ?? null) : null

  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger
        render={
          (trigger as React.ReactElement | undefined) ?? (
            <Button variant="ghost" size="icon-sm" aria-label={t("Add to board")} title={t("Add to board")} className={cn(tone === "light" && ON_BACKDROP)}>
              <FolderPlus />
            </Button>
          )
        }
      />
      <PopoverContent aria-label={t("Add to board")} align="center" className="w-64 p-2.5">
        <div className="flex flex-col gap-2">
          <p className="px-1 text-xs font-semibold">{t("Add to board")}</p>
          {boards.length > 0 ? (
            <ul className="-m-1 flex max-h-50 flex-col gap-0.5 overflow-y-auto p-1">
              {boards.map((board) => (
                <li key={board.id}>
                  <button
                    type="button"
                    disabled={mutateItems.isPending}
                    onClick={() => mutateItems.mutate({ board, ids: [...fileIds] })}
                    className="flex h-7 w-full items-center gap-2 rounded-sm px-2 text-left text-xs transition-colors outline-none hover:bg-muted focus-visible:ring-3 focus-visible:ring-focus-ring"
                  >
                    <Folder className="size-3.5 shrink-0 text-muted-foreground" aria-hidden />
                    <span title={board.name} className="min-w-0 flex-1 truncate">{board.name}</span>
                    <span className="font-mono text-[0.6875rem] text-muted-foreground tabular-nums">{board.item_count}</span>
                  </button>
                </li>
              ))}
            </ul>
          ) : boardsFailure ? (
            <LoadFailed error={boardsFailure.error} retrying={boardsFailure.retrying} onRetry={() => void boardsList.refetch()} className="px-1 py-1 text-xs" />
          ) : boardsList.isPending ? (
            <p role="status" className="px-1 text-xs text-muted-foreground">{t("Loading…")}</p>
          ) : (
            <p className="px-1 text-xs text-muted-foreground">{t("No boards yet")}</p>
          )}
          {activeBoard ? (
            <Button
              variant="ghost"
              size="sm"
              className="h-7 justify-start px-2 text-xs text-destructive hover:text-destructive"
              disabled={mutateItems.isPending}
              onClick={() => mutateItems.mutate({ board: activeBoard, ids: [...fileIds], remove: true })}
            >
              <Trash2 className="size-3.5" aria-hidden />
              {t("Remove from “{{name}}”", { name: activeBoard.name })}
            </Button>
          ) : null}
          <form
            className="flex items-center gap-1 border-t border-border/70 pt-2"
            onSubmit={(e) => {
              e.preventDefault()
              const name = quickName.trim()
              if (name && !createAndAssign.isPending) createAndAssign.mutate({ name, ids: [...fileIds] })
            }}
          >
            <Input value={quickName} onChange={(e) => setQuickName(e.target.value)} placeholder={t("New board")} aria-label={t("New board")} className="h-7 flex-1 text-xs" />
            <Button type="submit" size="icon-sm" className="h-7 w-7 shrink-0" disabled={!quickName.trim() || createAndAssign.isPending} aria-label={t("Create board")}>
              <Check className="size-3.5" aria-hidden />
            </Button>
          </form>
        </div>
      </PopoverContent>
    </Popover>
  )
}
