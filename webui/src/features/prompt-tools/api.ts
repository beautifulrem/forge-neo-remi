/** `/api/v2/prompt-tools` client endpoints and TanStack Query keys/config loader. */
import { queryOptions, useQuery } from "@tanstack/react-query"
import type { components } from "@/api/gen/schema"
import { apiUrl, client, unwrap } from "@/api/http"
import { queryClient } from "@/api/queries"

type Schemas = components["schemas"]

export type PromptToolsConfig = Schemas["PromptToolsConfig"]
export type TagSettings = Schemas["PromptToolsTagSettings"]
export type CompletionItem = Schemas["PromptCompletionItem"]
export type CompletionMode = "tag" | "lora" | "embedding" | "chant" | "network" | "wildcard" | "wildcard-value"
export type CompletionType = CompletionItem["type"]
export type TagInfo = Schemas["PromptTagInfo"]
export type TagCategory = Schemas["PromptTagCategory"]
export type HistoryItem = Schemas["PromptHistoryItem"]
export type Collection = Schemas["PromptCollection"]
export type Favorite = Schemas["PromptFavorite"]
export type FavoritesPage = Schemas["Page_PromptFavorite_"]
export type FavoriteKind = Favorite["kind"]
export type FavoritePatch = Schemas["PromptFavoritePatch"]
export type FavoritesExport = Schemas["PromptFavoritesExport"]
export type CompletionQuery = { mode: CompletionMode; q: string; negative?: boolean; limit?: number; wildcard?: string }
export type HistoryField = "prompt" | "negative"

export const LOOKUP_CHUNK = 500
export const TRANSLATE_CHUNK = 200

export function chunks<T>(items: readonly T[], size: number): T[][] {
  const out: T[][] = []
  for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size))
  return out
}

function repeatedQuery(query: Record<string, unknown>): string {
  const params = new URLSearchParams()
  for (const [k, v] of Object.entries(query)) {
    for (const item of Array.isArray(v) ? v : [v]) if (item !== undefined && item !== null && item !== "") params.append(k, String(item))
  }
  return params.toString()
}

export const promptToolsApi = {
  config: (signal?: AbortSignal) => unwrap(client.GET("/api/v2/prompt-tools/config", { signal })),
  complete: (query: CompletionQuery, signal?: AbortSignal) =>
    unwrap(client.GET("/api/v2/prompt-tools/complete", { params: { query: { negative: false, ...query } }, signal })).then((r) => r.items),
  recordUse: (body: { name: string; type: CompletionType; negative: boolean }) => unwrap(client.POST("/api/v2/prompt-tools/usage", { body })),
  lookup: async (tags: string[], signal?: AbortSignal): Promise<Record<string, TagInfo>> => {
    const parts = await Promise.all(chunks(tags, LOOKUP_CHUNK).map((t) => unwrap(client.POST("/api/v2/prompt-tools/lookup", { body: { tags: t }, signal })).then((r) => r.tags)))
    return Object.assign({}, ...parts) as Record<string, TagInfo>
  },
  translate: async (texts: string[], target: string): Promise<{ provider: string; translations: (string | null)[] }> => {
    const parts = await Promise.all(chunks(texts, TRANSLATE_CHUNK).map((t) => unwrap(client.POST("/api/v2/prompt-tools/translate", { body: { texts: t, target } }))))
    return { provider: parts[0]?.provider ?? "", translations: parts.flatMap((r) => r.translations) }
  },
  generate: (body: { description: string; prompt?: string; negative?: boolean }, signal?: AbortSignal) =>
    unwrap(client.POST("/api/v2/prompt-tools/generate", { body: { prompt: "", negative: false, ...body }, signal })).then((r) => r.prompt),
  setTranslationKey: (key: string) => unwrap(client.PUT("/api/v2/prompt-tools/translation-key", { body: { key } })),
  groups: (locale: string, signal?: AbortSignal) =>
    unwrap(client.GET("/api/v2/prompt-tools/groups", { params: { query: { locale } }, signal })).then((r) => r.categories),

  history: {
    list: (query: { q?: string; field?: HistoryField; cursor?: string | null; limit?: number }, signal?: AbortSignal) =>
      unwrap(client.GET("/api/v2/prompt-tools/history", { params: { query }, signal })),
    add: (body: { prompt?: string; negative_prompt?: string; tab?: string }) =>
      unwrap(client.POST("/api/v2/prompt-tools/history", { body: { prompt: "", negative_prompt: "", tab: "", ...body } })),
    rename: (id: string, name: string, field?: HistoryField) =>
      unwrap(client.PATCH("/api/v2/prompt-tools/history/{entry_id}", { params: { path: { entry_id: id } }, body: { name, field: field ?? null } })),
    remove: (id: string, field?: HistoryField) =>
      unwrap(client.DELETE("/api/v2/prompt-tools/history/{entry_id}", { params: { path: { entry_id: id }, query: { field } } })),
    clear: () => unwrap(client.DELETE("/api/v2/prompt-tools/history", { params: { query: { keep_named: true } } })),
  },

  collections: {
    list: (signal?: AbortSignal) => unwrap(client.GET("/api/v2/prompt-tools/collections", { signal })),
    create: (name: string) => unwrap(client.POST("/api/v2/prompt-tools/collections", { body: { name } })),
    rename: (id: string, name: string) =>
      unwrap(client.PATCH("/api/v2/prompt-tools/collections/{collection_id}", { params: { path: { collection_id: id } }, body: { name } })),
    remove: (id: string) => unwrap(client.DELETE("/api/v2/prompt-tools/collections/{collection_id}", { params: { path: { collection_id: id } } })),
  },

  favorites: {
    list: (query: { collection?: string; kind?: FavoriteKind[]; q?: string; cursor?: string | null; limit?: number }, signal?: AbortSignal) =>
      unwrap(client.GET("/api/v2/prompt-tools/favorites", { params: { query }, querySerializer: repeatedQuery, signal })),
    add: (body: { text: string; kind: FavoriteKind; name?: string; collection_id?: string | null }) =>
      unwrap(client.POST("/api/v2/prompt-tools/favorites", { body: { name: "", collection_id: null, ...body } })),
    update: (id: string, body: FavoritePatch) =>
      unwrap(client.PATCH("/api/v2/prompt-tools/favorites/{favorite_id}", { params: { path: { favorite_id: id } }, body })),
    remove: (id: string) => unwrap(client.DELETE("/api/v2/prompt-tools/favorites/{favorite_id}", { params: { path: { favorite_id: id } } })),
    exportUrl: () => apiUrl("/prompt-tools/favorites-export"),
    import: (data: FavoritesExport) => unwrap(client.POST("/api/v2/prompt-tools/favorites-import", { body: data })),
  },
}

export const toolKeys = {
  all: ["prompt-tools"] as const,
  config: ["prompt-tools", "config"] as const,
  groups: (locale: string) => ["prompt-tools", "groups", locale] as const,
  lookup: (tags: readonly string[]) => ["prompt-tools", "lookup", ...tags] as const,
  history: (field: string, q: string) => ["prompt-tools", "history", field, q] as const,
  collections: ["prompt-tools", "collections"] as const,
  favorites: (filter: string, kind: string, q: string) => ["prompt-tools", "favorites", filter, kind, q] as const,
}

export const configQuery = queryOptions({
  queryKey: toolKeys.config,
  queryFn: ({ signal }) => promptToolsApi.config(signal),
  staleTime: Infinity,
  retry: false,
  retryOnMount: false,
})

export const useToolsConfig = (): PromptToolsConfig | undefined => useQuery(configQuery).data

let failedAt = 0
export async function loadConfig(): Promise<PromptToolsConfig | null> {
  const cached = queryClient.getQueryData<PromptToolsConfig>(toolKeys.config)
  if (cached) return cached
  if (Date.now() - failedAt < 30_000) return null
  try {
    return await queryClient.fetchQuery(configQuery)
  } catch {
    failedAt = Date.now()
    return null
  }
}
