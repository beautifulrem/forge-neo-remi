/** Reference slot badge formatting and ordered list edit helpers for `image-list`. */
export type SlotFormatSpec = { template: string; start?: number }

export function moveItem<T>(items: readonly T[], from: number, to: number): T[] {
  const next = [...items]
  if (from < 0 || from >= next.length) return next
  const [item] = next.splice(from, 1)
  next.splice(Math.min(Math.max(to, 0), next.length), 0, item as T)
  return next
}

export const removeAt = <T,>(items: readonly T[], index: number): T[] => items.filter((_, i) => i !== index)
export const replaceAt = <T,>(items: readonly T[], index: number, item: T): T[] => items.map((x, i) => (i === index ? item : x))
export const selectionAfterRemove = (index: number, length: number): number => (length <= 1 ? -1 : Math.min(index, length - 2))

export function formatSlotToken(index: number, spec?: string | SlotFormatSpec | null): string {
  const template = typeof spec === "string" ? spec.trim() : spec?.template?.trim()
  const explicitStart = typeof spec === "object" && spec !== null ? spec.start : undefined
  if (!template) return `Image ${index + 1}`
  if (template.includes("{i0}")) return template.replace(/\{i0\}/g, String(index))
  if (template.includes("{n}")) return template.replace(/\{n\}/g, String(index + 1))
  if (template.includes("{i1}")) return template.replace(/\{i1\}/g, String(index + 1))
  if (template.includes("{i}")) {
    const start = explicitStart ?? (/(?:^|_)ref(?:_image)?_\{i\}/i.test(template) ? 0 : 1)
    return template.replace(/\{i\}/g, String(index + start))
  }
  return `${template} ${index + (explicitStart ?? 1)}`
}

export function resolveSlotFormat(options: {
  propFormat?: string | null; schemaFormat?: string | null; schemaStart?: number | null; preset?: string | null; checkpoint?: string | null; tab?: string | null
}): SlotFormatSpec {
  const spec = resolveListFormat(options)
  return options.tab === "img2img" && /^picture \{i\}$/i.test(spec.template) ? { ...spec, start: (spec.start ?? 1) + 1 } : spec
}

function resolveListFormat(o: Parameters<typeof resolveSlotFormat>[0]): SlotFormatSpec {
  if (o.propFormat?.trim()) return { template: o.propFormat.trim(), start: o.schemaStart ?? undefined }
  if (o.schemaFormat?.trim()) return { template: o.schemaFormat.trim(), start: o.schemaStart ?? undefined }
  for (const raw of [o.preset, o.checkpoint]) {
    if (typeof raw !== "string" || !raw.trim()) continue
    const s = raw.toLowerCase()
    if (s === "qwen21" || s.includes("qwen21") || s.includes("qwen-image-2.1") || s.includes("qwen_image_2.1") || s.includes("moss") || s.includes("kromoss")) return { template: "<image_{i}>", start: 1 }
    if (s === "qwen" || s.includes("qwen-image")) return { template: "Picture {i}", start: 1 }
    if (s === "flux3" || s === "klein" || s.includes("flux3") || s.includes("flux-3") || s.includes("flux.3") || s.includes("fibo")) return { template: "ref_image_{i}", start: 0 }
  }
  return { template: "Image {n}", start: 1 }
}
