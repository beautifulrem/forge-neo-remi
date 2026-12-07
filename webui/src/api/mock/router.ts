/** Shared mock router, HTTP errors, pagination, and idempotency helpers. */

export type MockHandler = (match: RegExpExecArray, body: unknown, url: URL, headers?: Headers) => unknown | Promise<unknown>
export type MockRoute = [method: string, pattern: RegExp, handler: MockHandler]

export class MockHttpError extends Error {
  readonly status: number
  readonly body: unknown
  constructor(status: number, body: unknown) {
    super(`HTTP ${status}`)
    this.status = status
    this.body = body
  }
}

export function refused(status: number, template: string, params: Record<string, string> = {}): MockHttpError {
  const detail = template.replace(/\{\{(\w+)\}\}/g, (match, name: string) => params[name] ?? match)
  return new MockHttpError(status, { detail, template, params })
}

export const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

export function route(
  method: string,
  pattern: string | RegExp,
  handler: (ctx: { params: string[]; match: RegExpExecArray; body: unknown; url: URL; headers: Headers }) => unknown | Promise<unknown>,
): MockRoute {
  const regex =
    typeof pattern === "string"
      ? new RegExp(`^${pattern.replace(/:(\w+)\*/g, "(.+)").replace(/:(\w+)/g, "([^/]+)")}$`)
      : pattern
  return [
    method,
    regex,
    (match, body, url, headers = new Headers()) =>
      handler({ params: match.slice(1).map((p) => decodeURIComponent(p ?? "")), match, body, url, headers }),
  ]
}

export function paginate<T>(items: readonly T[], url: URL, defaultLimit = 50, maxLimit = 200, offsetParam?: string) {
  const offset = Number((offsetParam ? url.searchParams.get(offsetParam) : null) ?? url.searchParams.get("cursor") ?? 0) || 0
  const limit = Math.min(maxLimit, Number(url.searchParams.get("limit") ?? defaultLimit) || defaultLimit)
  const page = items.slice(offset, offset + limit)
  return { items: page, next_cursor: offset + limit < items.length ? String(offset + limit) : null, total: items.length }
}

export function idempotent<T>(cache: Map<string, T>, headers: Headers, create: () => T, cap = 100): T {
  const key = headers.get("Idempotency-Key")
  const hit = key ? cache.get(key) : undefined
  if (hit !== undefined) return hit
  const value = create()
  if (key) {
    cache.set(key, value)
    if (cache.size > cap) cache.delete(cache.keys().next().value!)
  }
  return value
}

export function countBy<T>(items: Iterable<T>, pick: (item: T) => string | null | undefined): Map<string, number> {
  const counts = new Map<string, number>()
  for (const item of items) {
    const key = pick(item)
    if (key) counts.set(key, (counts.get(key) ?? 0) + 1)
  }
  return counts
}

export function findOr404<T>(items: readonly T[], match: (item: T) => boolean, detail: string): T {
  const found = items.find(match)
  if (!found) throw new MockHttpError(404, { detail })
  return found
}

export function removeOr404<T>(items: T[], match: (item: T) => boolean, detail: string): void {
  const idx = items.findIndex(match)
  if (idx < 0) throw new MockHttpError(404, { detail })
  items.splice(idx, 1)
}
