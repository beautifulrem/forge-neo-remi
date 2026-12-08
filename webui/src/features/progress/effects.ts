/**
 * Side effects while generating: the screen wake lock, progress in the
 * document title, and a sound / browser notification when results arrive
 * while the page is not in front.
 */
import { useEffect } from "react"
import { create } from "zustand"
import { clientOption } from "@/api/app-options"
import { api } from "@/api/endpoints"
import { keys, queryClient } from "@/api/queries"
import type { Bootstrap } from "@/api/types"
import type { RunningJob } from "@/api/progress"
import { progressFraction } from "@/api/progress"
import { i18n, t } from "@/i18n"
import type { GenerateTab } from "./run-controller"

type WakeLockSentinelLike = { release: () => Promise<void>; released?: boolean }
type WakeLockLike = { request: (type: "screen") => Promise<WakeLockSentinelLike> }

/** Keeps the screen awake while `active` (re-acquired when the tab becomes visible again). */
export function useWakeLock(active: boolean) {
  useEffect(() => {
    const wakeLock = (navigator as Navigator & { wakeLock?: WakeLockLike }).wakeLock
    if (!active || !wakeLock) return
    let sentinel: WakeLockSentinelLike | null = null
    let requesting = false
    let disposed = false
    const acquire = () => {
      if (requesting || document.visibilityState !== "visible" || (sentinel && !sentinel.released)) return
      requesting = true
      wakeLock
        .request("screen")
        .then((lock) => {
          if (disposed) void lock.release().catch(() => {})
          else sentinel = lock
        })
        .catch(() => {})
        .finally(() => {
          requesting = false
        })
    }
    acquire()
    document.addEventListener("visibilitychange", acquire)
    return () => {
      disposed = true
      document.removeEventListener("visibilitychange", acquire)
      void sentinel?.release().catch(() => {})
    }
  }, [active])
}

/**
 * The time a job has left: "12 s" (in `language`, the render's: see `formatDuration`), "2:05",
 * "1:02:05".
 */
export function formatEta(seconds: number | null | undefined, language = i18n.language): string | null {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return null
  const s = Math.max(0, Math.round(seconds))
  if (s >= 3600) return `${Math.floor(s / 3600)}:${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`
  return s >= 60 ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}` : t("{{seconds}} s", { seconds: s, lng: language })
}

/** The status of a running job: the server's text, else the step (before the first step, while the model loads: "Starting…"). */
export function stepText(job: Pick<RunningJob, "text" | "step" | "steps">): string {
  if (job.text) return t(job.text)
  return job.steps ? t("Step {{step}} of {{steps}}", { step: job.step, steps: job.steps }) : t("Starting…")
}

/** "[42%] ETA 12 s" while `job` runs; the title the app set is restored afterwards. */
export function useProgressTitle(job: RunningJob | null, enabled: boolean) {
  const fraction = progressFraction(job)
  const percent = fraction === null ? null : Math.round(fraction * 100)
  const eta = formatEta(job?.eta)
  useEffect(() => {
    if (!enabled || percent === null) return
    const base = document.title.replace(/^\[\d+%\][^·]*· /, "")
    const shown = `[${percent}%]${eta ? ` ${t("ETA {{eta}}", { eta })}` : ""} · ${base}`
    document.title = shown
    return () => {
      // the app may have renamed the page meanwhile (a route or language change): keep its title
      if (document.title === shown) document.title = base
    }
  }, [enabled, percent, eta])
}

let sound: HTMLAudioElement | null = null

/**
 * Plays the user's `notification.mp3` (WebUI folder, served from
 * /user-assets) when they added one, as the setting describes; silent otherwise.
 * `volume` 0–100.
 */
export function playNotificationSound(volume: number) {
  const assets = queryClient.getQueryData<Bootstrap>(keys.app)?.user_assets ?? []
  if (volume <= 0 || !assets.includes("notification.mp3") || typeof Audio === "undefined") return
  sound ??= new Audio(api.userAssetUrl("notification.mp3"))
  sound.volume = Math.min(1, volume / 100)
  sound.currentTime = 0
  // Autoplay can be blocked until the user interacted with the page.
  void sound.play().catch(() => {})
}

/** Generated images among `images` outputs: a batch's grid (`return_grid`) is not counted. */
export function resultCount(images: number): number {
  return images > 1 && clientOption("return_grid") ? images - 1 : images
}

/** Sound and, when allowed, a browser notification, if the page is not in front. */
export function notifyResults(images: number) {
  const count = resultCount(images)
  if (typeof document === "undefined" || (document.visibilityState === "visible" && document.hasFocus())) return
  if (clientOption("notification_audio")) playNotificationSound(clientOption("notification_volume"))
  if (typeof Notification === "undefined" || Notification.permission !== "granted" || count <= 0) return
  const notification = new Notification("Remi", {
    body: t("Images generated: {{count}}", { count }),
    tag: "remi-generation",
  })
  notification.onclick = () => {
    window.focus()
    notification.close()
  }
}

export function notificationsAvailable(): boolean {
  return typeof Notification !== "undefined"
}

/** Generate tabs currently showing progress over the stage (so GenerateBar avoids duplicating it). */
export const useStageOverlay = create<Partial<Record<GenerateTab, number>>>(() => ({}))

/** Marks `tab`'s stage as showing its progress while the calling component is mounted. */
export function useShowsStageProgress(tab: GenerateTab) {
  useEffect(() => {
    useStageOverlay.setState((s) => ({ [tab]: (s[tab] ?? 0) + 1 }))
    return () => useStageOverlay.setState((s) => ({ [tab]: Math.max(0, (s[tab] ?? 0) - 1) }))
  }, [tab])
}
