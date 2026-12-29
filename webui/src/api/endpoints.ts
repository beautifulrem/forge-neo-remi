/**
 * Typed endpoint functions for /api/v2, built on the generated OpenAPI client:
 * paths, parameters and bodies are checked against the server at compile time.
 */
import type { components, paths } from "./gen/schema"
import { apiUrl, idempotencyKey, RequestError, ROOT, req } from "./http"
import type {
  ActionRequest,
  ActionResponse,
  BoardCreate,
  BoardUpdate,
  Bootstrap,
  ChainCreateRequest,
  ChainListResponse,
  ChainPreviewRequest,
  ChainRerunRequest,
  ChainTemplate,
  ChainTemplateCreate,
  CompareRequest,
  CompareResult,
  FormTab,
  GalleryQuery,
  ImportSource,
  InfotextParsed,
  JobChain,
  JobRequest,
  JobsQuery,
  NetworkQuery,
  OptionsResponse,
  PageSchema,
  ParamValues,
  PromptStyle,
  PromptUpsampleRequest,
  Recipe,
  RecipeApplyRequest,
  RecipeApplyResponse,
  RecipeCreate,
  RecipeImportRequest,
  RecipeListResponse,
  RecipeQuery,
  RecipeUpdate,
  StageSpec,
  TabSchema,
  TokenCountRequest,
} from "./types"

type S = components["schemas"]
type ChainListQuery = NonNullable<paths["/api/v2/chains"]["get"]["parameters"]["query"]>

const normalizeStage = (stage: StageSpec): S["StageSpecModel"] => ({
  ...(stage.index !== undefined ? { index: stage.index } : {}),
  kind: stage.kind,
  name: stage.name ?? "",
  enabled: stage.enabled ?? true,
  tab: stage.tab ?? "",
  core: stage.core ?? {},
  scripts: stage.scripts ?? {},
  config: stage.config ?? {},
})

const enc = encodeURIComponent
const RESUBMIT_DELAY_MS = 1000
const by = <P extends Record<string, unknown>>(path: P, signal?: AbortSignal) => ({ params: { path }, ...(signal ? { signal } : {}) })
const jobId = (job_id: string, signal?: AbortSignal) => by({ job_id }, signal)
const chainId = (chain_id: string, signal?: AbortSignal) => by({ chain_id }, signal)
const boardId = (board_id: string) => by({ board_id })
const recipeId = (recipe_id: string) => by({ recipe_id })
const netPath = (kind: string, name: string, signal?: AbortSignal) => by({ kind, name }, signal)

/** `POST /jobs` with an `Idempotency-Key`; retries once after a transport drop with the same key. */
async function createJob(body: JobRequest, key: string) {
  const send = () =>
    req.POST("/api/v2/jobs", { params: { header: { "idempotency-key": key } }, body: { priority: 0, repeat: 1, forever: false, ...body } })
  try {
    return await send()
  } catch (error) {
    if (!(error instanceof RequestError)) throw error
    await new Promise((resolve) => setTimeout(resolve, RESUBMIT_DELAY_MS))
    return send()
  }
}

export const api = {
  app: (signal?: AbortSignal) => req.GET("/api/v2/app", { signal }) as Promise<Bootstrap>,

  auth: {
    status: (signal?: AbortSignal) => req.GET("/api/v2/auth/status", { signal }),
    login: (username: string, password: string) => req.POST("/api/v2/auth/login", { body: { username, password } }),
    logout: () => req.POST("/api/v2/auth/logout"),
  },

  schema: (tab: FormTab, signal?: AbortSignal) => req.GET("/api/v2/schema/{tab}", by({ tab }, signal)) as Promise<TabSchema>,
  pageSchema: (id: string, signal?: AbortSignal) => req.GET("/api/v2/pages/{page_id}", by({ page_id: id }, signal)) as Promise<PageSchema>,
  action: (owner: string, action: string, body: ActionRequest) =>
    req.POST("/api/v2/actions/{owner}/{action}", { ...by({ owner, action }), body }) as Promise<ActionResponse>,

  jobs: {
    create: (body: JobRequest, key: string = idempotencyKey()) => createJob(body, key),
    list: (query: JobsQuery = {}, signal?: AbortSignal) => req.GET("/api/v2/jobs", { params: { query }, signal }),
    get: (id: string, signal?: AbortSignal) => req.GET("/api/v2/jobs/{job_id}", jobId(id, signal)),
    remove: (id: string) => req.DELETE("/api/v2/jobs/{job_id}", jobId(id)),
    interrupt: (id: string) => req.POST("/api/v2/jobs/{job_id}/interrupt", jobId(id)),
    skip: (id: string) => req.POST("/api/v2/jobs/{job_id}/skip", jobId(id)),
    retry: (id: string) => req.POST("/api/v2/jobs/{job_id}/retry", jobId(id)),
    duplicate: (id: string) => req.POST("/api/v2/jobs/{job_id}/duplicate", jobId(id)),
    update: (id: string, body: { priority?: number | null; forever?: boolean | null }) =>
      req.PATCH("/api/v2/jobs/{job_id}", { ...jobId(id), body }),
    updateParams: (id: string, body: { core: ParamValues; scripts: Record<string, ParamValues> }) =>
      req.PUT("/api/v2/jobs/{job_id}/params", { ...jobId(id), body }),
    star: (ids: string[], starred: boolean) => req.POST("/api/v2/jobs/star", { body: { ids, starred } }),
    clearHistory: (keepStarred = true) => req.POST("/api/v2/jobs/clear-history", { body: { keep_starred: keepStarred } }),
  },

  queue: {
    items: (signal?: AbortSignal) => req.GET("/api/v2/queue/items", { signal }),
    status: (signal?: AbortSignal) => req.GET("/api/v2/queue", { signal }),
    pause: () => req.POST("/api/v2/queue/pause"),
    resume: () => req.POST("/api/v2/queue/resume"),
    move: (body: { id: string; after?: string | null; before?: string | null; priority?: number | null }) =>
      req.POST("/api/v2/queue/move", { body }),
    stopForever: () => req.POST("/api/v2/queue/stop-forever"),
    interruptAll: (clearQueue = false) => req.POST("/api/v2/interrupt", { body: { clear_queue: clearQueue } }),
    importSources: (signal?: AbortSignal) => req.GET("/api/v2/queue/import", { signal }),
    importFrom: (source: ImportSource) => req.POST("/api/v2/queue/import/{source}", by({ source })),
  },

  gallery: {
    list: (query: GalleryQuery = {}, signal?: AbortSignal) => req.GET("/api/v2/gallery", { params: { query }, signal }),
    facets: (signal?: AbortSignal) => req.GET("/api/v2/gallery/facets", { signal }),
    get: (id: string, signal?: AbortSignal) => req.GET("/api/v2/gallery/{file_id}", by({ file_id: id }, signal)),
    star: (ids: string[], starred: boolean) => req.POST("/api/v2/gallery/star", { body: { ids, starred } }),
    remove: (ids: string[], deleteFiles = false) => req.POST("/api/v2/gallery/delete", { body: { ids, delete_files: deleteFiles } }),
    zip: (ids: string[]) => req.POST("/api/v2/gallery/zip", { body: { ids } }),
    reveal: (id: string) => req.POST("/api/v2/gallery/{file_id}/reveal", by({ file_id: id })),
    lineage: (id: string, signal?: AbortSignal) => req.GET("/api/v2/gallery/{file_id}/lineage", by({ file_id: id }, signal)),
    compare: (body: CompareRequest, signal?: AbortSignal) => req.POST("/api/v2/gallery/compare", { body, signal }) as Promise<CompareResult>,
  },

  boards: {
    list: (signal?: AbortSignal) => req.GET("/api/v2/boards", { signal }),
    create: (body: BoardCreate) => req.POST("/api/v2/boards", { body: { description: "", ...body } }),
    update: (id: string, body: BoardUpdate) => req.PATCH("/api/v2/boards/{board_id}", { ...boardId(id), body }),
    delete: (id: string) => req.DELETE("/api/v2/boards/{board_id}", boardId(id)),
    addItems: (id: string, fileIds: readonly string[]) =>
      req.POST("/api/v2/boards/{board_id}/items", { ...boardId(id), body: { file_ids: [...fileIds] } }),
    removeItems: (id: string, fileIds: readonly string[]) =>
      req.POST("/api/v2/boards/{board_id}/items/remove", { ...boardId(id), body: { file_ids: [...fileIds] } }),
  },

  chains: {
    list: (query: ChainListQuery = {}, signal?: AbortSignal) =>
      req.GET("/api/v2/chains", { params: { query }, signal }) as Promise<ChainListResponse>,
    templates: (signal?: AbortSignal) =>
      req.GET("/api/v2/chains/templates", { signal }) as Promise<Omit<S["Items_ChainTemplateModel_"], "items"> & { items: ChainTemplate[] }>,
    createTemplate: (body: ChainTemplateCreate) =>
      req.POST("/api/v2/chains/templates", {
        body: { description: "", tags: [], ...body, stages: body.stages.map(normalizeStage) },
      }) as Promise<ChainTemplate>,
    deleteTemplate: (id: string) => req.DELETE("/api/v2/chains/templates/{template_id}", by({ template_id: id })),
    preview: (body: ChainPreviewRequest, signal?: AbortSignal) =>
      req.POST("/api/v2/chains/preview", { body: { ...body, stages: body.stages.map(normalizeStage) }, signal }),
    create: (body: ChainCreateRequest, key: string | null = idempotencyKey()) =>
      req.POST("/api/v2/chains", {
        params: { header: key ? { "idempotency-key": key } : undefined },
        body: { name: "", run_now: true, priority: 0, ...body, stages: body.stages.map(normalizeStage) },
      }) as Promise<JobChain>,
    get: (id: string, signal?: AbortSignal) => req.GET("/api/v2/chains/{chain_id}", chainId(id, signal)) as Promise<JobChain>,
    rerun: (id: string, body: ChainRerunRequest = {}) => {
      const { stages, ...rest } = body
      return req.POST("/api/v2/chains/{chain_id}/rerun", {
        ...chainId(id),
        body: { force_stages: [], ...rest, ...(stages ? { stages: stages.map(normalizeStage) } : {}) },
      }) as Promise<JobChain>
    },
    pause: (id: string) => req.POST("/api/v2/chains/{chain_id}/pause", chainId(id)) as Promise<JobChain>,
    resume: (id: string) => req.POST("/api/v2/chains/{chain_id}/resume", chainId(id)) as Promise<JobChain>,
    cancel: (id: string) => req.POST("/api/v2/chains/{chain_id}/cancel", chainId(id)) as Promise<JobChain>,
  },

  recipes: {
    list: (query: RecipeQuery = {}, signal?: AbortSignal) =>
      req.GET("/api/v2/recipes", { params: { query }, signal }) as Promise<RecipeListResponse>,
    create: (body: RecipeCreate) =>
      req.POST("/api/v2/recipes", {
        body: { description: "", capabilities: [], tab: "txt2img", core_patch: {}, scripts_patch: {}, tags: [], ...body },
      }) as Promise<Recipe>,
    update: (id: string, body: RecipeUpdate) => req.PATCH("/api/v2/recipes/{recipe_id}", { ...recipeId(id), body }) as Promise<Recipe>,
    delete: (id: string) => req.DELETE("/api/v2/recipes/{recipe_id}", recipeId(id)),
    apply: (id: string, body: RecipeApplyRequest = {}) =>
      req.POST("/api/v2/recipes/{recipe_id}/apply", {
        ...recipeId(id),
        body: { core: {}, scripts: {}, check_conflicts: true, ...body },
      }) as Promise<RecipeApplyResponse>,
    exportRecipes: (signal?: AbortSignal) =>
      req.GET("/api/v2/recipes/export", { signal }) as Promise<Omit<S["RecipeExport"], "recipes"> & { recipes: Recipe[] }>,
    importRecipes: (body: RecipeImportRequest) =>
      req.POST("/api/v2/recipes/import", {
        body: { version: 1, overwrite: false, ...body },
      }) as Promise<Omit<S["RecipeImportResult"], "items"> & { items: Recipe[] }>,
  },

  workers: {
    status: (signal?: AbortSignal) => req.GET("/api/v2/workers", { signal }),
    restart: (id: string) => req.POST("/api/v2/workers/{worker_id}/restart", by({ worker_id: id })),
  },

  promptTools: {
    upsample: (body: PromptUpsampleRequest, signal?: AbortSignal) =>
      req.POST("/api/v2/prompt-tools/upsample", {
        body: {
          reference_file_ids: [],
          reference_images: [],
          mode: "auto",
          current: "",
          negative: false,
          instructions: "",
          temperature: 0.7,
          max_tokens: 1024,
          ...body,
        },
        signal,
      }),
  },

  scanOutputs: () => req.POST("/api/v2/outputs/refresh"),
  pngInfo: (fileId: string, signal?: AbortSignal) => req.POST("/api/v2/pnginfo", { body: { file_id: fileId }, signal }),

  upload: (file: Blob, name = file instanceof File ? file.name : "upload") => {
    const form = new FormData()
    form.append("file", file, name)
    // SAFETY: http.ts sends FormData as-is while generated schema types multipart as `{ file: string }`.
    return req.POST("/api/v2/uploads", { body: form as unknown as { file: string } })
  },

  fileUrl: (id: string) => apiUrl(`/files/${enc(id)}`),
  downloadUrl: (id: string) => apiUrl(`/files/${enc(id)}`, { download: 1 }),
  thumbUrl: (id: string, width?: number) => apiUrl(`/thumbs/${enc(id)}`, { w: width }),
  userAssetUrl: (name: string) => apiUrl(`/user-assets/${enc(name)}`),

  outputs: (query: { cursor?: string | null; q?: string } = {}, signal?: AbortSignal) =>
    req.GET("/api/v2/outputs", { params: { query }, signal }),
  saveOutputs: (body: { ids: string[]; zip?: boolean }) => req.POST("/api/v2/outputs/save", { body: { zip: false, ...body } }),

  networks: {
    kinds: (signal?: AbortSignal) => req.GET("/api/v2/networks", { signal }),
    list: (kind: string, query: NetworkQuery = {}, signal?: AbortSignal) =>
      req.GET("/api/v2/networks/{kind}", { params: { path: { kind }, query }, signal }),
    facets: (kind: string, query: Omit<NetworkQuery, "cursor" | "limit" | "sort" | "order"> = {}, signal?: AbortSignal) =>
      req.GET("/api/v2/networks/{kind}/facets", { params: { path: { kind }, query }, signal }),
    meta: (kind: string, name: string, signal?: AbortSignal) => req.GET("/api/v2/networks/{kind}/{name}/meta", netPath(kind, name, signal)),
    editMeta: (kind: string, name: string, userMetadata: Record<string, unknown>, replace = false) =>
      req.PATCH("/api/v2/networks/{kind}/{name}/meta", { ...netPath(kind, name), body: { user_metadata: userMetadata, replace } }),
    setPreview: (kind: string, name: string, fileId: string) =>
      req.PUT("/api/v2/networks/{kind}/{name}/preview", { ...netPath(kind, name), body: { file_id: fileId } }),
    openFolder: (kind: string, name: string) => req.POST("/api/v2/networks/{kind}/{name}/open-folder", netPath(kind, name)),
    refresh: (kind?: string) => (kind ? req.POST("/api/v2/networks/{kind}/refresh", by({ kind })) : req.POST("/api/v2/networks/refresh")),
  },

  options: (signal?: AbortSignal) => req.GET("/api/v2/options", { signal }) as Promise<OptionsResponse>,
  patchOptions: (values: Record<string, unknown>) => req.PATCH("/api/v2/options", { body: values }) as Promise<OptionsResponse>,
  parseInfotext: (text: string, tab?: FormTab | null) =>
    req.POST("/api/v2/infotext/parse", { body: tab ? { text, tab } : { text } }) as Promise<InfotextParsed>,
  models: (signal?: AbortSignal) => req.GET("/api/v2/models", { signal }),
  refreshModels: () => req.POST("/api/v2/models/refresh"),
  countTokens: (body: TokenCountRequest, signal?: AbortSignal) =>
    req.POST("/api/v2/prompt/tokens", { body: { steps: 20, styles: [], negative: false, ...body }, signal }),
  imageInfo: (fileId: string, tab?: FormTab | null) =>
    req.POST("/api/v2/infotext/image", { body: tab ? { file_id: fileId, tab } : { file_id: fileId } }),
  i18n: (locale: string) => req.GET("/api/v2/i18n/{locale}", by({ locale })) as Promise<Record<string, string>>,

  styles: {
    list: (signal?: AbortSignal) => req.GET("/api/v2/styles", { signal }),
    apply: (body: { prompt: string; negative_prompt: string; styles: string[] }) => req.POST("/api/v2/styles/apply", { body }),
    save: (style: PromptStyle) =>
      req.PUT("/api/v2/styles/{name}", { ...by({ name: style.name }), body: { prompt: style.prompt, negative_prompt: style.negative_prompt } }),
    remove: (name: string) => req.DELETE("/api/v2/styles/{name}", by({ name })),
  },

  validateOptions: (values: Record<string, unknown>, signal?: AbortSignal) => req.POST("/api/v2/options/validate", { body: values, signal }),

  extensions: {
    list: (signal?: AbortSignal) => req.GET("/api/v2/extensions", { signal }),
    diagnostics: (signal?: AbortSignal) => req.GET("/api/v2/extensions/diagnostics", { signal }),
    configure: (body: { disabled?: string[]; disable_all?: "none" | "extra" | "all" }) => req.PATCH("/api/v2/extensions", { body }),
    check: (name: string, signal?: AbortSignal) => req.POST("/api/v2/extensions/{name}/check", by({ name }, signal)),
    update: (names: string[]) => req.POST("/api/v2/extensions/update", { body: { names } }),
    install: (body: { url: string; branch?: string | null; dirname?: string | null }) => req.POST("/api/v2/extensions/install", { body }),
    uninstall: (name: string) => req.DELETE("/api/v2/extensions/{name}", by({ name })),
    index: (query: { url?: string; refresh?: boolean } = {}, signal?: AbortSignal) =>
      req.GET("/api/v2/extensions/index", { params: { query }, signal }),
    states: {
      list: (signal?: AbortSignal) => req.GET("/api/v2/extensions/config-states", { signal }),
      get: (id: string, signal?: AbortSignal) => req.GET("/api/v2/extensions/config-states/{state_id}", by({ state_id: id }, signal)),
      save: (name: string) => req.POST("/api/v2/extensions/config-states", { body: { name } }),
      remove: (id: string) => req.DELETE("/api/v2/extensions/config-states/{state_id}", by({ state_id: id })),
      restore: (id: string) =>
        req.POST("/api/v2/extensions/config-states/{state_id}/restore", { ...by({ state_id: id }), body: { what: "extensions" } }),
    },
  },

  system: {
    status: (signal?: AbortSignal) => req.GET("/api/v2/server/status", { signal }),
    reload: () => req.POST("/api/v2/server/reload"),
    restart: () => req.POST("/api/v2/server/restart"),
    ping: (signal?: AbortSignal) => req.GET("/internal/ping", { signal }) as Promise<{ instance?: string }>,
    sysinfo: (signal?: AbortSignal) => req.GET("/api/v2/sysinfo", { signal }) as Promise<Record<string, unknown>>,
    sysinfoDownloadUrl: () => `${ROOT}/internal/sysinfo-download`,
    checkSysinfo: (text: string) => req.POST("/api/v2/sysinfo/check", { body: { text } }),
    licenses: (signal?: AbortSignal) => req.GET("/api/v2/licenses", { signal }),
    unloadModel: () => req.POST("/api/v2/models/unload"),
    reloadModel: (force = false) => req.POST("/api/v2/models/reload", { body: { force } }),
    loadedModels: (signal?: AbortSignal) => req.GET("/api/v2/models/loaded", { signal }),
    hashStatus: (signal?: AbortSignal) => req.GET("/api/v2/models/hashes", { signal }),
    hashCheckpoints: (threads: number) => req.POST("/api/v2/models/hashes", { body: { threads } }),
  },
}
