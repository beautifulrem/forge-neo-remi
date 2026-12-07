/**
 * Query keys and cache helpers for Cross-Model Parameter Recipes (`/api/v2/recipes`),
 * backed by `@/api/endpoints`.
 */
import { queryOptions } from "@tanstack/react-query"
import { api } from "@/api/endpoints"
import { queryClient } from "@/api/queries"
import { routeHref } from "@/app/router"
import type { RecipeListResponse, RecipeQuery } from "@/api/types"

export type { RecipeQuery }

/** The Recipes library (Queue's Recipes view). */
export const RECIPES_HREF = routeHref({ name: "queue", query: new URLSearchParams({ view: "recipes" }) })

export const recipeKeys = {
  all: ["recipes"] as const,
  list: (filters: RecipeQuery = {}) => ["recipes", "list", filters] as const,
}

export function refreshRecipes() {
  void queryClient.invalidateQueries({ queryKey: recipeKeys.all })
}

export async function listRecipes(query: RecipeQuery = {}, signal?: AbortSignal): Promise<RecipeListResponse> {
  const data = await api.recipes.list(query, signal)
  return { items: Array.isArray(data?.items) ? data.items : [], total: typeof data?.total === "number" ? data.total : 0 }
}

export const recipesQuery = (query: RecipeQuery = {}) =>
  queryOptions({
    queryKey: recipeKeys.list(query),
    queryFn: ({ signal }) => listRecipes(query, signal),
    staleTime: 15_000,
  })
