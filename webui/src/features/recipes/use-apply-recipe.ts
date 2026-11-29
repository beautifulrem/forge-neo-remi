/**
 * Applying a recipe onto a generation form, shared by the Recipes library (Queue) and the Recipes
 * picker in Generate's Parameters pane: the server merges it onto the form's values with its
 * conflict and capability checks (`POST /recipes/{id}/apply`), and the form takes the result.
 */
import { useMutation } from "@tanstack/react-query"
import { useTranslation } from "react-i18next"
import { toast } from "sonner"
import { api } from "@/api/endpoints"
import { queryClient, schemaQuery } from "@/api/queries"
import type { FormTab } from "@/api/types"
import { errorText } from "@/features/errors/error-text"
import { noteText } from "@/features/queue/notes"
import { noteLines } from "@/lib/toast"
import { ensureSchemaLoaded, schemaSettled } from "@/pages/generate/use-form-loader"
import { getFormStore } from "@/ui/form-store"
import { lockNote } from "@/ui/locks"
import { appliedRecipeValues, applyRecipeEntries, conflictOverrides } from "./capture"
import type { Recipe } from "./types"

/**
 * A mutation applying a recipe: onto `target` (the form in view) when given, else onto the form the
 * recipe was captured from.
 */
export function useApplyRecipe(target?: FormTab) {
  const { t } = useTranslation()
  return useMutation({
    mutationFn: async (recipe: Recipe) => {
      const formTab = target ?? recipe.tab
      const formStore = getFormStore(formTab)
      if (formStore.getState().revision === 0) ensureSchemaLoaded(formStore, await queryClient.ensureQueryData(schemaQuery(formTab)))
      await schemaSettled(formStore)
      const store = formStore.getState()
      // the server checks conflicts and capabilities: a failed apply is reported, not replaced by a local one
      const res = await api.recipes.apply(recipe.id, {
        tab: formTab,
        core: store.values.core ?? {},
        scripts: Object.fromEntries(Object.entries(store.values).filter(([k]) => k !== "core")),
      })
      const { core, scripts } = appliedRecipeValues(res, recipe)
      const tab = target ?? res.tab ?? recipe.tab
      const warnings = res.warning_notes ?? res.warnings ?? []
      const applied = await applyRecipeEntries(tab, core, scripts)
      // values a toggle lock kept, then the ones the conflict locks change once the form resolves them again
      const { index } = getFormStore(tab).getState()
      const inForm = (ref: string) => index.inputs.get(ref.slice(0, ref.indexOf(".")))?.has(ref.slice(ref.indexOf(".") + 1)) ?? false
      const resolved = conflictOverrides(res).filter((ref) => inForm(ref) && !applied.locked.includes(ref))
      const overridden = [...applied.locked, ...resolved]
      return { recipe, count: Math.max(0, applied.count - resolved.length), warnings, overridden: lockNote(index, overridden) }
    },
    onSuccess: ({ recipe, count, warnings, overridden }) => {
      toast.success(t("Recipe “{{name}}” applied ({{count}} params)", { name: recipe.name, count }), {
        description: noteLines(...warnings.map((warning) => noteText(warning)), overridden),
      })
    },
    onError: (error) => toast.error(t("Could not apply recipe"), { description: errorText(error, { 404: t("The recipe was deleted meanwhile.") }) }),
  })
}
