/** Virtualized queued jobs list with pointer/keyboard drag reorder, priority menus, and actions. */
import { defaultRangeExtractor, useVirtualizer } from "@tanstack/react-virtual"
import { useEffect, useLayoutEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { api } from "@/api/endpoints"
import { keys, queryClient } from "@/api/queries"
import type { Job } from "@/api/types"
import { ArrowDownToLine, ArrowUpToLine, Copy, Ellipsis, Flag, GripVertical, PencilLine, X } from "@/components/icons"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { cn } from "@/lib/utils"
import { openJob } from "./edit-session"
import { act, dropTarget, duplicate, formLabel, jobTitle, moveIndex, planMove, PRIORITIES, priorityLabel, removeJob, setPriority } from "./queries"

type Grab = { id: string; order: readonly Job[]; via: "pointer" | "keyboard" }
type MoveTexts = { failure: string; started: string }

const ROW = 49
const EDGE = 48

async function commitMove(latest: readonly Job[], from: number, to: number, texts: MoveTexts) {
  const plan = planMove(latest, from, to)
  if (!plan) return
  const byId = new Map(latest.map((j) => [j.id, j]))
  await queryClient.cancelQueries({ queryKey: keys.queueItems })
  queryClient.setQueryData<Job[]>(
    keys.queueItems,
    plan.order.map((id) => (id === plan.id && plan.priority !== null ? { ...byId.get(id)!, priority: plan.priority } : byId.get(id)!)),
  )
  await act(() => api.queue.move({ id: plan.id, after: plan.after, before: plan.before, priority: plan.priority }), texts.failure, undefined, { 409: texts.started })
}

function scrollParent(el: HTMLElement | null): HTMLElement | null {
  for (let node = el?.parentElement; node; node = node.parentElement) {
    const { overflowY } = getComputedStyle(node)
    if (overflowY === "auto" || overflowY === "scroll") return node
  }
  return el ? ((document.scrollingElement as HTMLElement | null) ?? document.documentElement) : null
}

function JobMenu({ job, jobs }: { job: Job; jobs: readonly Job[] }) {
  const { t } = useTranslation()
  const failure: MoveTexts = { failure: t("Could not move the job"), started: t("The job started meanwhile and was not moved.") }
  const index = jobs.findIndex((i) => i.id === job.id)
  return (
    <DropdownMenu>
      <DropdownMenuTrigger render={<Button variant="ghost" size="icon-sm" aria-label={t("More actions for job #{{seq}}", { seq: job.seq })} />}>
        <Ellipsis />
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="min-w-52">
        <DropdownMenuItem onClick={() => void duplicate(job)} disabled={!job.replayable}><Copy />{t("Duplicate")}</DropdownMenuItem>
        <DropdownMenuItem onClick={() => void commitMove(jobs, index, 0, failure)} disabled={index <= 0}><ArrowUpToLine />{t("Move to top")}</DropdownMenuItem>
        <DropdownMenuItem onClick={() => void commitMove(jobs, index, jobs.length - 1, failure)} disabled={index === -1 || index === jobs.length - 1}>
          <ArrowDownToLine />{t("Move to bottom")}
        </DropdownMenuItem>
        <DropdownMenuSub>
          <DropdownMenuSubTrigger><Flag />{t("Priority")}</DropdownMenuSubTrigger>
          <DropdownMenuSubContent>
            <DropdownMenuRadioGroup value={String(job.priority)} onValueChange={(v) => void setPriority(job, Number(v))}>
              {PRIORITIES.map((p) => (
                <DropdownMenuRadioItem key={p.value} value={String(p.value)}>{t(p.label)}</DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
          </DropdownMenuSubContent>
        </DropdownMenuSub>
        <DropdownMenuSeparator />
        <DropdownMenuItem variant="destructive" onClick={() => void removeJob(job)}><X />{t("Cancel job")}</DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}

export function PendingList({ jobs }: { jobs: readonly Job[] }) {
  "use no memo"
  const { t, i18n } = useTranslation()
  const [grab, setGrab] = useState<Grab | null>(null)
  const [announcement, setAnnouncement] = useState("")
  const rows = useRef(new Map<string, HTMLLIElement>())
  const latestIds = new Set(jobs.map((j) => j.id))
  const list = grab ? grab.order.filter((j) => j.id === grab.id || latestIds.has(j.id)) : jobs
  const grabbedIndex = grab ? list.findIndex((j) => j.id === grab.id) : -1

  const [listElement, setListElement] = useState<HTMLOListElement | null>(null)
  const [scroller, setScroller] = useState<HTMLElement | null>(null)
  const [margin, setMargin] = useState(0)
  useLayoutEffect(() => setScroller(scrollParent(listElement)), [listElement])
  useLayoutEffect(() => {
    if (!listElement || !scroller) return
    const update = () => setMargin(Math.round(listElement.getBoundingClientRect().top - scroller.getBoundingClientRect().top + scroller.scrollTop))
    update()
    const observer = new ResizeObserver(update)
    observer.observe(scroller.firstElementChild ?? scroller)
    return () => observer.disconnect()
  }, [listElement, scroller])

  // oxlint-disable-next-line react/incompatible-library -- opted out of memoisation above
  const virtualizer = useVirtualizer({
    count: list.length,
    getScrollElement: () => scroller,
    estimateSize: () => ROW,
    overscan: 8,
    scrollMargin: margin,
    getItemKey: (i) => list[i]?.id ?? i,
    rangeExtractor: (range) => {
      const indexes = defaultRangeExtractor(range)
      return grabbedIndex >= 0 && !indexes.includes(grabbedIndex) ? [...indexes, grabbedIndex].sort((a, b) => a - b) : indexes
    },
  })

  const grabbedId = grab?.via === "keyboard" ? grab.id : null
  const orderKey = list.map((j) => j.id).join()
  useEffect(() => {
    if (!grabbedId) return
    const handle = rows.current.get(grabbedId)?.querySelector<HTMLButtonElement>("button[aria-roledescription]")
    if (handle && document.activeElement !== handle) handle.focus({ preventScroll: true })
  }, [grabbedId, orderKey])

  const failure: MoveTexts = { failure: t("Could not move the job"), started: t("The job started meanwhile and was not moved.") }

  const moveTo = (to: number) => {
    if (!grab) return
    const cur = list.findIndex((j) => j.id === grab.id)
    const target = Math.max(0, Math.min(list.length - 1, to))
    if (cur === -1 || cur === target) return
    const order = moveIndex(list, cur, target)
    setGrab({ ...grab, order })
    if (grab.via === "keyboard") {
      virtualizer.scrollToIndex(target, { align: "auto" })
      setAnnouncement(t("Position {{index}} of {{count}}", { index: target + 1, count: order.length }))
    }
  }

  const drop = () => {
    if (!grab) return
    setGrab(null)
    const target = dropTarget(jobs, list, grab.id)
    if (!target) {
      setAnnouncement(t("The job started meanwhile and was not moved."))
      return
    }
    setAnnouncement(t("Dropped at position {{index}}", { index: target.to + 1 }))
    void commitMove(jobs, target.from, target.to, failure)
  }

  const cancel = () => {
    if (!grab) return
    setGrab(null)
    setAnnouncement(t("Move cancelled"))
  }

  const indexAt = (clientY: number) => {
    const y = clientY - (listElement?.getBoundingClientRect().top ?? 0)
    let count = 0
    for (const m of virtualizer.measurementsCache) {
      if (m.index === grabbedIndex) continue
      if (m.start - margin + m.size / 2 < y) count++
      else break
    }
    return count
  }

  const autoScroll = (clientY: number) => {
    if (!scroller) return
    const rect = scroller.getBoundingClientRect()
    if (clientY < rect.top + EDGE) scroller.scrollBy({ top: -ROW / 2 })
    else if (clientY > rect.bottom - EDGE) scroller.scrollBy({ top: ROW / 2 })
  }

  return (
    <>
      <ol ref={setListElement} aria-label={t("Queued jobs")} className="relative" style={{ height: virtualizer.getTotalSize() }}>
        {virtualizer.getVirtualItems().map((virtual) => {
          const job = list[virtual.index]
          if (!job) return null
          const index = virtual.index
          const grabbed = grab?.id === job.id
          const priority = priorityLabel(job.priority)
          const created = new Date(job.created_at)
          return (
            <li
              key={job.id}
              data-index={index}
              aria-posinset={index + 1}
              aria-setsize={list.length}
              ref={(el) => {
                if (el) {
                  rows.current.set(job.id, el)
                  virtualizer.measureElement(el)
                } else rows.current.delete(job.id)
              }}
              className={cn("absolute inset-x-0 top-0", grabbed && "z-10")}
              style={{ transform: `translateY(${virtual.start - margin}px)` }}
            >
              <div className={cn("flex items-center gap-2 border-b py-1.5 pr-1.5 pl-1", grabbed && "rounded-md border-transparent bg-popover shadow-lg")}>
                <button
                  type="button"
                  aria-roledescription={t("sortable")}
                  aria-label={t("Move job #{{seq}}", { seq: job.seq })}
                  aria-pressed={grabbed}
                  aria-describedby="queue-reorder-help"
                  className="grid h-9 w-6 shrink-0 cursor-grab touch-none place-items-center rounded-md text-muted-foreground outline-none hover:bg-muted hover:text-foreground focus-visible:ring-3 focus-visible:ring-focus-ring active:cursor-grabbing"
                  onPointerDown={(e) => {
                    if (e.button !== 0 || grab) return
                    e.currentTarget.setPointerCapture?.(e.pointerId)
                    setGrab({ id: job.id, order: [...jobs], via: "pointer" })
                  }}
                  onPointerMove={(e) => {
                    if (grab?.via !== "pointer") return
                    autoScroll(e.clientY)
                    moveTo(indexAt(e.clientY))
                  }}
                  onPointerUp={() => grab?.via === "pointer" && drop()}
                  onPointerCancel={() => grab?.via === "pointer" && cancel()}
                  onKeyDown={(e) => {
                    if (e.key === " " || e.key === "Enter") {
                      e.preventDefault()
                      if (grab?.id === job.id) drop()
                      else if (!grab) {
                        setGrab({ id: job.id, order: [...jobs], via: "keyboard" })
                        setAnnouncement(t("Picked up job #{{seq}} at position {{index}}. Use the arrow keys to move it, Space to drop, Escape to cancel.", { seq: job.seq, index: index + 1 }))
                      }
                    } else if (grab?.id === job.id && (e.key === "ArrowUp" || e.key === "ArrowDown")) {
                      e.preventDefault()
                      moveTo(index + (e.key === "ArrowUp" ? -1 : 1))
                    } else if (e.key === "Escape" && grab) {
                      e.preventDefault()
                      cancel()
                    } else if (e.key === "Tab" && grab) {
                      cancel()
                    }
                  }}
                >
                  <GripVertical className="size-4" aria-hidden />
                </button>
                <span className="w-7 shrink-0 text-center text-xs font-medium text-muted-foreground tabular-nums" aria-hidden>{index + 1}</span>
                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm" title={job.summary ?? undefined}>{jobTitle(job, i18n.language)}</p>
                  <p className="flex items-center gap-x-1.5 truncate text-xs text-muted-foreground tabular-nums">
                    <span>#{job.seq}</span>
                    <span>{formLabel(job.tab, i18n.language)}</span>
                    <span>{Number.isNaN(created.getTime()) ? "" : created.toLocaleTimeString(i18n.language, { hour: "2-digit", minute: "2-digit" })}</span>
                    {job.forever ? <span>· {t("Generate forever")}</span> : null}
                    {job.source ? <span>· {t("Imported")}</span> : null}
                  </p>
                </div>
                {priority ? <Badge variant={job.priority > 0 ? "secondary" : "outline"} className="shrink-0">{t(priority)}</Badge> : null}
                <Button variant="ghost" size="icon-sm" aria-label={t("Edit job #{{seq}}", { seq: job.seq })} title={t("Edit")} onClick={() => void openJob(job.id)}>
                  <PencilLine />
                </Button>
                <JobMenu job={job} jobs={jobs} />
              </div>
            </li>
          )
        })}
      </ol>
      <p id="queue-reorder-help" className="sr-only">{t("Press Space to pick the job up, the arrow keys to move it, Space again to drop it.")}</p>
      <p role="status" aria-live="assertive" className="sr-only">{announcement}</p>
    </>
  )
}
