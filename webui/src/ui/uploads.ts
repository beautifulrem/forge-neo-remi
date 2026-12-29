/**
 * Uploads (POST /api/v2/uploads) and their local previews. Images are shown
 * from a local object URL right after upload; ids restored from elsewhere
 * (patches, infotext paste) fall back to the server's /files/{id}.
 *
 * Object URLs pin the file's bytes in memory, so they are revoked when no
 * form references the id any more (checked when an input drops an id and
 * after every new upload), and at most `MAX_PREVIEWS` are kept.
 */
import { useEffect, useState } from "react"
import { create } from "zustand"
import { api } from "@/api/endpoints"
import type { Upload } from "@/api/types"
import { t } from "@/i18n"
import { failureText } from "@/features/errors/error-text"
import { showToast } from "@/lib/toast"
import { allFormStores } from "./form-store"

export type UploadInfo = Pick<Upload, "id"> &
  Partial<Omit<Upload, "id">> & {
    url?: string
    /** True when the uploaded image carries an alpha / transparency channel. */
    hasAlpha?: boolean
    /** ms timestamp of the upload */
    at?: number
  }

/**
 * Fast header inspection for PNG (color types 4/6 or tRNS chunk) and WebP
 * (VP8X alpha bit / VP8L lossless) without decoding pixels onto a canvas.
 */
export function detectAlphaFromBytes(bytes: Uint8Array): boolean {
  // PNG signature: 89 50 4E 47 0D 0A 1A 0A; IHDR color type is at byte 25
  if (
    bytes.length >= 26 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  ) {
    const colorType = bytes[25]
    if (colorType === 4 || colorType === 6) return true
    // Scan early chunks for tRNS (indexed transparency)
    for (let i = 33; i + 8 <= bytes.length; ) {
      const length = ((bytes[i]! << 24) | (bytes[i + 1]! << 16) | (bytes[i + 2]! << 8) | bytes[i + 3]!) >>> 0
      const type = String.fromCharCode(bytes[i + 4]!, bytes[i + 5]!, bytes[i + 6]!, bytes[i + 7]!)
      if (type === "tRNS") return true
      if (type === "IDAT" || type === "IEND") break
      i += 12 + length
    }
    return false
  }
  // WebP: RIFF....WEBP + VP8X (flags byte at offset 20, bit 4 = alpha) or VP8L (offset 24 bit 4 = alpha)
  if (
    bytes.length >= 21 &&
    bytes[0] === 0x52 &&
    bytes[1] === 0x49 &&
    bytes[2] === 0x46 &&
    bytes[3] === 0x46 &&
    bytes[8] === 0x57 &&
    bytes[9] === 0x45 &&
    bytes[10] === 0x42 &&
    bytes[11] === 0x50
  ) {
    const chunk = String.fromCharCode(bytes[12]!, bytes[13]!, bytes[14]!, bytes[15]!)
    if (chunk === "VP8X") return Boolean(bytes[20]! & 0x10)
    if (chunk === "VP8L" && bytes.length >= 25) return Boolean(bytes[24]! & 0x10)
  }
  return false
}

async function detectFileAlpha(file: File): Promise<boolean> {
  if (file.type !== "image/png" && file.type !== "image/webp" && !/\.(png|webp)$/i.test(file.name)) return false
  try {
    const slice = file.slice(0, 4096)
    const buffer = typeof slice.arrayBuffer === "function" ? await slice.arrayBuffer() : null
    return buffer ? detectAlphaFromBytes(new Uint8Array(buffer)) : false
  } catch {
    return false
  }
}

type UploadState = { byId: Record<string, UploadInfo> }

const useUploads = create<UploadState>()(() => ({ byId: {} }))

/** Local previews kept at most; older ones fall back to the server URL. */
export const MAX_PREVIEWS = 24
/** Metadata entries kept at most; oldest unreferenced entries without a live preview are evicted. */
export const MAX_METADATA_ENTRIES = 128
/** A fresh upload is not yet in a form (its input stores the id after the whole batch). */
const GRACE_MS = 10_000

/** Each uploader keeps its completed IDs until the caller can commit the whole batch. */
// An explicit release during this interval remembers the exact upload to release afterwards.
type PendingBatch = Map<string, UploadInfo | undefined>
const pendingBatches = new Set<PendingBatch>()

/** Collects IDs in pending uploads and string values across all form stores (values are JSON). */
function referencedIds(): Set<string> {
  const refs = new Set<string>()
  for (const batch of pendingBatches) for (const id of batch.keys()) refs.add(id)
  const collect = (value: unknown): void => {
    if (typeof value === "string") {
      refs.add(value)
    } else if (Array.isArray(value)) {
      for (const item of value) collect(item)
    } else if (value !== null && typeof value === "object") {
      for (const item of Object.values(value)) collect(item)
    }
  }
  for (const store of allFormStores()) {
    for (const owner of Object.values(store.getState().values)) {
      for (const value of Object.values(owner)) collect(value)
    }
  }
  return refs
}

/**
 * Evicts the oldest unreferenced metadata-only entries (those without a live preview `url`)
 * when `byId` exceeds `MAX_METADATA_ENTRIES`. Form-referenced entries and entries with live
 * preview URLs are never evicted.
 */
function pruneMetadata(
  byId: Record<string, UploadInfo>,
  refs?: ReadonlySet<string>,
  keepId?: string,
): Record<string, UploadInfo> {
  const keys = Object.keys(byId)
  let excess = keys.length - MAX_METADATA_ENTRIES
  if (excess <= 0) return byId
  const active = refs ?? referencedIds()
  let next: Record<string, UploadInfo> | null = null
  for (const id of keys) {
    if (excess <= 0) break
    if (id === keepId) continue
    const info = byId[id]
    if (info?.url || active.has(id)) continue
    next ??= { ...byId }
    delete next[id]
    excess--
  }
  return next ?? byId
}

/**
 * Revokes the previews of `ids` that no form references (all previews older
 * than the grace period when omitted), caps the rest, and prunes excess
 * unreferenced metadata entries.
 */
function sweep(ids?: readonly string[], keepId?: string) {
  const byId = useUploads.getState().byId
  const now = Date.now()
  const candidates = ids ?? Object.keys(byId).filter((id) => now - (byId[id]?.at ?? 0) > GRACE_MS)
  const refs = referencedIds()
  const revoked = new Set(candidates.filter((id) => byId[id]?.url && !refs.has(id)))
  // Insertion order is upload order: the oldest previews go first.
  const live = Object.keys(byId).filter((id) => byId[id]?.url && !revoked.has(id))
  for (const id of live.slice(0, Math.max(0, live.length - MAX_PREVIEWS))) revoked.add(id)
  let next = byId
  if (revoked.size > 0) {
    next = { ...byId }
    for (const id of revoked) {
      const info = next[id]
      if (!info?.url) continue
      URL.revokeObjectURL(info.url)
      // Keep the metadata (file name); the preview falls back to /files/{id}.
      next[id] = { ...info, url: undefined }
    }
  }
  const pruned = pruneMetadata(next, refs, keepId)
  if (pruned !== byId) useUploads.setState({ byId: pruned })
}

/** Drops the local preview of an upload once no form uses it (after the caller's state update). */
export function releaseUpload(id: string, owner?: UploadInfo) {
  queueMicrotask(() => {
    // A delayed cleanup must leave a later upload of the same content alone.
    const current = useUploads.getState().byId[id]
    if (owner && current !== owner) return
    for (const batch of pendingBatches) if (batch.has(id)) batch.set(id, current)
    sweep([id])
  })
}

export async function uploadFile(file: File, isCurrent?: () => boolean): Promise<UploadInfo> {
  return uploadOne(file, isCurrent)
}

async function uploadOne(file: File, isCurrent?: () => boolean, batch?: PendingBatch): Promise<UploadInfo> {
  const [result, hasAlpha] = await Promise.all([api.upload(file), detectFileAlpha(file)])
  if (isCurrent && !isCurrent()) return { id: result.id }
  const serverAlpha = (result as { has_alpha?: boolean; mode?: string }).has_alpha === true || (result as { mode?: string }).mode === "RGBA"
  const isImage = file.type.startsWith("image/")
  batch?.set(result.id, undefined)
  const existing = useUploads.getState().byId[result.id]
  const refs = referencedIds()
  // The server deduplicates by content. Another caller can still be decoding this URL before its form stores the ID.
  const info: UploadInfo = {
    ...result,
    name: result.name ?? file.name,
    url: existing?.url ?? (isImage ? URL.createObjectURL(file) : undefined),
    hasAlpha: hasAlpha || serverAlpha || undefined,
    at: Date.now(),
  }
  useUploads.setState((s) => {
    const next = { ...s.byId }
    delete next[info.id]
    next[info.id] = info
    return { byId: pruneMetadata(next, refs, info.id) }
  })
  sweep(undefined, info.id)
  return info
}

/** Records alpha-channel presence on an upload entry (e.g. from image metadata or server info). */
export function markUploadAlpha(id: string, hasAlpha: boolean) {
  const current = useUploads.getState().byId[id]
  if (current?.hasAlpha === hasAlpha) return
  useUploads.setState((s) => {
    const next = { ...s.byId, [id]: { ...s.byId[id], id, hasAlpha } }
    return { byId: pruneMetadata(next, undefined, id) }
  })
}

/**
 * Records the pixel size of a file this tab did not upload (a result or
 * gallery image sent to a form), from the output's metadata: helpers that
 * need the size (the "Resize by" result size) then know it without loading
 * the image.
 */
export function describeFile(id: string, size: { width?: number | null; height?: number | null }) {
  const width = size.width ?? 0
  const height = size.height ?? 0
  if (!(width > 0 && height > 0)) return
  const current = useUploads.getState().byId[id]
  if (current?.width === width && current.height === height) return
  useUploads.setState((s) => {
    const next = { ...s.byId, [id]: { ...s.byId[id], id, width, height } }
    return { byId: pruneMetadata(next, undefined, id) }
  })
}

export function useUploadInfo(id: string | null | undefined): UploadInfo | null {
  const info = useUploads((s) => (id ? s.byId[id] : undefined))
  if (!id) return null
  return info?.url ? info : { ...info, id, url: api.fileUrl(id) }
}

export function imageFiles(list: FileList | readonly File[] | null | undefined): File[] {
  return Array.from(list ?? []).filter((file) => file.type.startsWith("image/"))
}

/** Uploads files, tracking busy state and reporting failures as toasts. */
export function useUploader() {
  const [busy, setBusy] = useState(0)
  const upload = async (files: readonly File[]): Promise<UploadInfo[]> => {
    if (files.length === 0) return []
    setBusy((n) => n + 1)
    const batch: PendingBatch = new Map()
    pendingBatches.add(batch)
    try {
      const settled = await Promise.allSettled(files.map((file) => uploadOne(file, undefined, batch)))
      const failed = settled.filter((r) => r.status === "rejected")
      if (failed.length > 0) {
        const reason = (failed[0] as PromiseRejectedResult).reason
        showToast("error", t("Upload failed"), failureText(reason))
      }
      return settled.flatMap((r) => (r.status === "fulfilled" ? [r.value] : []))
    } finally {
      setBusy((n) => n - 1)
      // The awaiting widget writes IDs in a microtask. Release only this batch on the next turn.
      setTimeout(() => {
        pendingBatches.delete(batch)
        const { byId } = useUploads.getState()
        const released = [...batch].flatMap(([id, owner]) => (owner && byId[id] === owner ? [id] : []))
        if (released.length > 0) sweep(released)
        // A failed batch may have had no successful upload to sweep expired previews.
        sweep()
      }, 0)
    }
  }
  return { upload, busy: busy > 0 }
}

/** Ids whose image dimensions are currently being probed (one Image load per id). */
const loadingSizes = new Set<string>()

/** Records (or clears with `null`) the pixel dimensions of file `id` in the upload metadata cache. */
export function rememberImageSize(id: string, size: { width: number; height: number } | null) {
  if (size && !(size.width > 0 && size.height > 0)) return
  const current = useUploads.getState().byId[id]
  if (size && current?.width === size.width && current.height === size.height) return
  if (!size && !current?.width && !current?.height) return
  useUploads.setState((s) => {
    const existing = s.byId[id]
    const next = { ...s.byId }
    if (size) next[id] = { ...existing, id, width: size.width, height: size.height }
    else if (existing) next[id] = { ...existing, width: undefined, height: undefined }
    return { byId: pruneMetadata(next, undefined, id) }
  })
}

/** The pixel size of file `id` (from upload/output metadata or probed once via `Image`, null until known). */
export function useImageSize(id: string | null): { width: number; height: number } | null {
  const info = useUploadInfo(id)
  const url = info?.url ?? null
  const width = info?.width ?? 0
  const height = info?.height ?? 0
  const known = width > 0 && height > 0

  useEffect(() => {
    if (!id || !url || known || loadingSizes.has(id)) return
    loadingSizes.add(id)
    const image = new Image()
    image.onload = () => {
      loadingSizes.delete(id)
      rememberImageSize(id, { width: image.naturalWidth, height: image.naturalHeight })
    }
    image.onerror = () => loadingSizes.delete(id)
    image.src = url
  }, [id, url, known])

  return id && known ? { width, height } : null
}

/** Test hook: the preview URL currently held for an id. */
export const previewUrlOf = (id: string) => useUploads.getState().byId[id]?.url
/** Test hook: number of upload metadata entries currently cached. */
export const uploadCacheSize = () => Object.keys(useUploads.getState().byId).length
/** Test hook: whether an upload id currently has a metadata entry in the cache. */
export const hasUploadEntry = (id: string) => id in useUploads.getState().byId
