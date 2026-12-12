// Generated from src/api/openapi.json by `pnpm gen:api` (tools/gen-api.mjs). Do not edit.

type Json<T> = { content: { "application/json": T } }
type S = components["schemas"]
type R = components["responses"]

export interface paths {
  "/api/v2/app": {
    get: {
      responses: {
        200: Json<S["Bootstrap"]>
      }
    }
  }
  "/api/v2/schema/{tab}": {
    get: {
      parameters: { path: { tab: "txt2img" | "img2img" | "extras" } }
      responses: {
        200: Json<S["TabSchema"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/pages": {
    get: {
      responses: {
        200: Json<S["PageInfo"][]>
      }
    }
  }
  "/api/v2/pages/{page_id}": {
    get: {
      parameters: { path: { page_id: string } }
      responses: {
        200: Json<S["PageSchema"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/actions/{owner}/{action}": {
    post: {
      parameters: { path: { owner: string; action: string } }
      requestBody: Json<S["ActionRequest"]>
      responses: {
        200: Json<Record<string, unknown>>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
        503: Json<S["Detail"]>
        504: Json<S["Detail"]>
      }
    }
  }
  "/api/v2/rules/derive": {
    post: {
      requestBody: Json<S["RulesRequest"]>
      responses: {
        200: Json<Record<string, unknown>>
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/presets": {
    get: {
      responses: {
        200: Json<S["PresetList"]>
      }
    }
  }
  "/api/v2/presets/{name}": {
    get: {
      parameters: { query?: { tab?: "txt2img" | "img2img" | "extras" }; path: { name: string } }
      responses: {
        200: Json<Record<string, unknown>>
        404: R["Detail404"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/infotext/parse": {
    post: {
      requestBody: Json<S["InfotextRequest"]>
      responses: {
        200: Json<S["InfotextParsed"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/infotext/image": {
    post: {
      requestBody: Json<S["ImageInfoRequest"]>
      responses: {
        200: Json<S["ImageInfo"]>
        404: R["Detail404"]
        415: R["Detail415"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/i18n/{locale}": {
    get: {
      parameters: { header?: { "if-none-match"?: string | null }; path: { locale: string } }
      responses: {
        200: Json<Record<string, string>>
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/models": {
    get: {
      responses: {
        200: Json<S["Models"]>
      }
    }
  }
  "/api/v2/models/refresh": {
    post: {
      responses: {
        200: R["Ok200"]
      }
    }
  }
  "/api/v2/models/unload": {
    post: {
      responses: {
        200: R["Ok200"]
      }
    }
  }
  "/api/v2/styles": {
    get: {
      responses: {
        200: Json<S["PromptStyle"][]>
      }
    }
  }
  "/api/v2/styles/{name}": {
    put: {
      parameters: { path: { name: string } }
      requestBody: Json<S["StyleBody"]>
      responses: {
        200: Json<S["PromptStyle"]>
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
    delete: {
      parameters: { path: { name: string } }
      responses: {
        204: R["Status204"]
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/styles/apply": {
    post: {
      requestBody: Json<S["StylesApplyRequest"]>
      responses: {
        200: Json<S["StylesApplied"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt/tokens": {
    post: {
      requestBody: Json<S["TokenCountRequest"]>
      responses: {
        200: Json<S["TokenCount"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/options": {
    get: {
      responses: {
        200: R["SettingsSchema200"]
      }
    }
    patch: {
      requestBody: Json<Record<string, unknown>>
      responses: {
        200: R["SettingsSchema200"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/jobs": {
    get: {
      parameters: { query?: { cursor?: string | null; limit?: number; status?: string | null; q?: string | null; starred?: boolean | null; tab?: "txt2img" | "img2img" | "extras" | null } }
      responses: {
        200: Json<S["Page_Job_"]>
        422: R["HTTPValidationError422"]
      }
    }
    post: {
      parameters: { header?: { "idempotency-key"?: string | null } }
      requestBody: Json<S["JobRequest"]>
      responses: {
        201: R["JobCreated201"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/jobs/{job_id}": {
    get: {
      parameters: { path: { job_id: string } }
      responses: {
        200: R["JobDetail200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["HTTPValidationError422"]
      }
    }
    delete: {
      parameters: { path: { job_id: string } }
      responses: {
        204: R["Status204"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["HTTPValidationError422"]
      }
    }
    patch: {
      parameters: { path: { job_id: string } }
      requestBody: Json<S["JobPatch"]>
      responses: {
        200: R["Job200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/jobs/{job_id}/interrupt": {
    post: {
      parameters: { path: { job_id: string } }
      responses: {
        200: R["Job200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/jobs/{job_id}/skip": {
    post: {
      parameters: { path: { job_id: string } }
      responses: {
        204: R["Status204"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/jobs/{job_id}/retry": {
    post: {
      parameters: { path: { job_id: string } }
      responses: {
        201: R["JobCreated201"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/queue": {
    get: {
      responses: {
        200: R["QueueStatus200"]
      }
    }
  }
  "/api/v2/queue/storage": {
    get: {
      responses: {
        200: Json<string[]>
      }
    }
  }
  "/api/v2/queue/items": {
    get: {
      responses: {
        200: Json<S["Job"][]>
      }
    }
  }
  "/api/v2/queue/reorder": {
    post: {
      requestBody: Json<S["ReorderRequest"]>
      responses: {
        200: R["QueueStatus200"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/queue/pause": {
    post: {
      responses: {
        200: R["QueueStatus200"]
      }
    }
  }
  "/api/v2/queue/resume": {
    post: {
      responses: {
        200: R["QueueStatus200"]
      }
    }
  }
  "/api/v2/queue/stop-forever": {
    post: {
      responses: {
        200: R["QueueStatus200"]
      }
    }
  }
  "/api/v2/interrupt": {
    post: {
      requestBody?: Json<S["InterruptRequest"] | null>
      responses: {
        200: R["QueueStatus200"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/uploads": {
    post: {
      requestBody: { content: { "multipart/form-data": {
          file: string
        } } }
      responses: {
        201: Json<S["Upload"]>
        400: Json<S["Detail"]>
        413: R["Detail413"]
        415: R["Detail415"]
        422: Json<S["Detail"]>
      }
    }
  }
  "/api/v2/files/{file_id}": {
    get: {
      parameters: { query?: { download?: boolean }; header?: { "if-none-match"?: string | null }; path: { file_id: string } }
      responses: {
        200: { content: { "application/octet-stream": unknown } }
        304: R["Status304"]
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/thumbs/{file_id}": {
    get: {
      parameters: { query?: { w?: number | null }; header?: { "if-none-match"?: string | null }; path: { file_id: string } }
      responses: {
        200: { content: { "image/webp": unknown } }
        304: R["Status304"]
        404: R["Detail404"]
        415: R["Detail415"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/outputs": {
    get: {
      parameters: { query?: { cursor?: string | null; q?: string | null; tab?: string | null; limit?: number } }
      responses: {
        200: Json<S["Page_OutputItem_"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/outputs/{file_id}": {
    delete: {
      parameters: { query?: { delete_file?: boolean }; path: { file_id: string } }
      responses: {
        204: R["Status204"]
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/outputs/save": {
    post: {
      requestBody: Json<S["SaveRequest"]>
      responses: {
        200: Json<S["SaveResult"]>
        404: R["Detail404"]
        415: R["Detail415"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/outputs/open-folder": {
    post: {
      requestBody: Json<S["OpenFolderRequest"]>
      responses: {
        200: R["Ok200"]
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/outputs/refresh": {
    post: {
      responses: {
        200: R["ScanResult200"]
      }
    }
  }
  "/api/v2/networks": {
    get: {
      responses: {
        200: Json<S["NetworkKind"][]>
      }
    }
  }
  "/api/v2/networks/refresh": {
    post: {
      responses: {
        200: R["Ok200"]
      }
    }
  }
  "/api/v2/networks/{kind}": {
    get: {
      parameters: { query?: { folder?: string | null; arch?: string[] | null; compatible?: boolean; q?: string | null; cursor?: string | null; offset?: number | null; limit?: number; sort?: string; order?: string }; path: { kind: string } }
      responses: {
        200: Json<S["Page_NetworkItem_"]>
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/networks/{kind}/facets": {
    get: {
      parameters: { query?: { folder?: string | null; arch?: string[] | null; compatible?: boolean; q?: string | null }; path: { kind: string } }
      responses: {
        200: Json<S["NetworkFacets"]>
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/networks/{kind}/refresh": {
    post: {
      parameters: { path: { kind: string } }
      responses: {
        200: R["Ok200"]
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/networks/{kind}/{name}/meta": {
    get: {
      parameters: { path: { kind: string; name: string } }
      responses: {
        200: R["NetworkMeta200"]
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
    patch: {
      parameters: { path: { kind: string; name: string } }
      requestBody: Json<S["UserMetadataPatch"]>
      responses: {
        200: R["NetworkMeta200"]
        404: R["Detail404"]
        409: R["Detail409_2"]
        422: Json<S["ValidationErrorBody"] | S["HTTPValidationError"]>
      }
    }
  }
  "/api/v2/networks/{kind}/{name}/preview": {
    put: {
      parameters: { path: { kind: string; name: string } }
      requestBody: Json<S["FileIdRequest"]>
      responses: {
        200: Json<S["NetworkItem"]>
        404: R["Detail404"]
        409: R["Detail409_2"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/networks/{kind}/{name}/open-folder": {
    post: {
      parameters: { path: { kind: string; name: string } }
      responses: {
        200: R["Ok200"]
        403: R["Detail403"]
        404: R["Detail404"]
        409: R["Detail409_2"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/extensions": {
    get: {
      responses: {
        200: R["ExtensionList200"]
      }
    }
    patch: {
      requestBody: Json<S["ExtensionsPatch"]>
      responses: {
        200: R["ExtensionList200"]
        403: R["Detail403"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/extensions/diagnostics": {
    get: {
      responses: {
        200: Json<S["ExtensionDiagnosticsResponse"]>
      }
    }
  }
  "/api/v2/extensions/check-updates": {
    post: {
      requestBody?: Json<S["ExtensionCheckRequest"] | null>
      responses: {
        200: R["ExtensionList200"]
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/extensions/{name}/check": {
    post: {
      parameters: { path: { name: string } }
      responses: {
        200: Json<S["ExtensionInfo"]>
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/extensions/update": {
    post: {
      requestBody: Json<S["ExtensionUpdateRequest"]>
      responses: {
        200: R["ExtensionList200"]
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["DetailOrHTTPValidationError422"]
        502: R["Detail502"]
      }
    }
  }
  "/api/v2/extensions/install": {
    post: {
      requestBody: Json<S["ExtensionInstallRequest"]>
      responses: {
        201: Json<S["ExtensionInfo"]>
        403: R["Detail403"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
        502: R["Detail502"]
      }
    }
  }
  "/api/v2/extensions/{name}": {
    delete: {
      parameters: { path: { name: string } }
      responses: {
        204: R["Status204"]
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/extensions/index": {
    get: {
      parameters: { query?: { url?: string | null; refresh?: boolean } }
      responses: {
        200: Json<S["ExtensionIndex"]>
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["DetailOrHTTPValidationError422"]
        502: R["Detail502"]
      }
    }
  }
  "/api/v2/extensions/config-states": {
    get: {
      responses: {
        200: Json<S["ConfigStateInfo"][]>
      }
    }
    post: {
      requestBody: Json<S["ConfigStateSave"]>
      responses: {
        201: Json<S["ConfigStateInfo"]>
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/extensions/config-states/{state_id}": {
    get: {
      parameters: { path: { state_id: string } }
      responses: {
        200: Json<S["ConfigStateDetail"]>
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
    delete: {
      parameters: { path: { state_id: string } }
      responses: {
        204: R["Status204"]
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/extensions/config-states/{state_id}/restore": {
    post: {
      parameters: { path: { state_id: string } }
      requestBody: Json<S["ConfigStateRestore"]>
      responses: {
        200: Json<S["RestoreResult"]>
        403: R["Detail403"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/auth/status": {
    get: {
      responses: {
        200: Json<S["AuthStatus"]>
      }
    }
  }
  "/api/v2/auth/login": {
    post: {
      requestBody: Json<S["LoginRequest"]>
      responses: {
        204: R["Status204"]
        401: Json<S["Detail"]>
        422: R["HTTPValidationError422"]
        429: Json<S["Detail"]>
      }
    }
  }
  "/api/v2/auth/logout": {
    post: {
      responses: {
        204: R["Status204"]
      }
    }
  }
  "/api/v2/server/reload": {
    post: {
      responses: {
        200: R["Ok200"]
      }
    }
  }
  "/api/v2/server/restart": {
    post: {
      responses: {
        200: R["Ok200"]
        501: Json<S["Detail"]>
      }
    }
  }
  "/api/v2/user-assets/{name}": {
    get: {
      parameters: { path: { name: string } }
      responses: {
        200: { content: { "text/css": unknown; "audio/mpeg": unknown } }
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/sysinfo": {
    get: {
      responses: {
        200: Json<Record<string, unknown>>
      }
    }
  }
  "/api/v2/server/status": {
    get: {
      responses: {
        200: Json<S["ServerStatus"]>
      }
    }
  }
  "/api/v2/models/reload": {
    post: {
      requestBody?: Json<S["ModelReloadRequest"] | null>
      responses: {
        200: R["Ok200"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/models/loaded": {
    get: {
      responses: {
        200: Json<S["LoadedModels"]>
      }
    }
  }
  "/api/v2/models/hashes": {
    get: {
      responses: {
        200: Json<S["HashProgress"]>
      }
    }
    post: {
      requestBody?: Json<S["HashRequest"] | null>
      responses: {
        202: Json<S["HashProgress"]>
        409: R["Detail409"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/licenses": {
    get: {
      responses: {
        200: Json<S["Licenses"]>
      }
    }
  }
  "/api/v2/sysinfo/check": {
    post: {
      requestBody: Json<S["SysinfoCheckRequest"]>
      responses: {
        200: Json<S["SysinfoCheck"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/options/validate": {
    post: {
      requestBody: Json<Record<string, unknown>>
      responses: {
        200: R["Ok200"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/jobs/{job_id}/duplicate": {
    post: {
      parameters: { path: { job_id: string } }
      responses: {
        201: R["JobCreated201"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/jobs/{job_id}/params": {
    put: {
      parameters: { path: { job_id: string } }
      requestBody: Json<S["JobParams"]>
      responses: {
        200: R["JobDetail200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/queue/move": {
    post: {
      requestBody: Json<S["MoveRequest"]>
      responses: {
        200: R["QueueStatus200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/jobs/star": {
    post: {
      requestBody: Json<S["StarRequest"]>
      responses: {
        200: R["Count200"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/jobs/clear-history": {
    post: {
      requestBody: Json<S["ClearHistoryRequest"]>
      responses: {
        200: R["Count200"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/queue/import": {
    get: {
      responses: {
        200: Json<S["ImportSourceInfo"][]>
      }
    }
  }
  "/api/v2/queue/import/{source}": {
    post: {
      parameters: { path: { source: "agent-scheduler" | "prompt-queue" } }
      responses: {
        200: Json<S["ImportReport"]>
        404: R["Detail404"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/gallery": {
    get: {
      parameters: { query?: { cursor?: string | null; limit?: number; q?: string | null; category?: "txt2img" | "img2img" | "extras" | "grids" | "saved" | "other" | null; model?: string | null; since?: string | null; until?: string | null; starred?: boolean | null; sort?: "newest" | "oldest" | "name" | "largest"; board_id?: string | null; folder?: string | null } }
      responses: {
        200: Json<S["Page_GalleryItem_"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/gallery/facets": {
    get: {
      responses: {
        200: Json<S["GalleryFacets"]>
      }
    }
  }
  "/api/v2/gallery/{file_id}": {
    get: {
      parameters: { path: { file_id: string } }
      responses: {
        200: Json<S["GalleryItem"]>
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/gallery/star": {
    post: {
      requestBody: Json<S["StarOutputsRequest"]>
      responses: {
        200: R["Count200"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/gallery/delete": {
    post: {
      requestBody: Json<S["DeleteOutputsRequest"]>
      responses: {
        200: R["Count200"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/gallery/zip": {
    post: {
      requestBody: Json<S["IdsRequest"]>
      responses: {
        200: Json<S["ZipResult"]>
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/gallery/{file_id}/reveal": {
    post: {
      parameters: { path: { file_id: string } }
      responses: {
        200: R["Ok200"]
        403: R["Detail403"]
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/pnginfo": {
    post: {
      requestBody: Json<S["FileIdRequest"]>
      responses: {
        200: Json<S["ImageMetadata"]>
        404: R["Detail404"]
        415: R["Detail415"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/boards": {
    get: {
      responses: {
        200: Json<S["Items_BoardItem_"]>
      }
    }
    post: {
      requestBody: Json<S["BoardCreate"]>
      responses: {
        201: Json<S["BoardItem"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/boards/{board_id}": {
    get: {
      parameters: { path: { board_id: string } }
      responses: {
        200: R["BoardItem200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
    delete: {
      parameters: { path: { board_id: string } }
      responses: {
        204: R["Status204"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
    patch: {
      parameters: { path: { board_id: string } }
      requestBody: Json<S["BoardUpdate"]>
      responses: {
        200: R["BoardItem200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/boards/{board_id}/items": {
    post: {
      parameters: { path: { board_id: string } }
      requestBody: Json<S["BoardItemsRequest"]>
      responses: {
        200: R["BoardItemsResult200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/boards/{board_id}/items/remove": {
    post: {
      parameters: { path: { board_id: string } }
      requestBody: Json<S["BoardItemsRequest"]>
      responses: {
        200: R["BoardItemsResult200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/boards/{board_id}/items/{file_id}": {
    delete: {
      parameters: { path: { board_id: string; file_id: string } }
      responses: {
        204: R["Status204"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/gallery/{file_id}/lineage": {
    get: {
      parameters: { path: { file_id: string } }
      responses: {
        200: Json<S["AssetLineage"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/gallery/compare": {
    post: {
      requestBody: Json<S["CompareRequest"]>
      responses: {
        200: Json<S["CompareResult"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/recipes": {
    get: {
      parameters: { query?: { q?: string | null; model_family?: string | null; tab?: "txt2img" | "img2img" | "extras" | null; tag?: string | null; capability?: string | null } }
      responses: {
        200: Json<S["RecipeList"]>
        422: R["HTTPValidationError422"]
      }
    }
    post: {
      requestBody: Json<S["RecipeCreate"]>
      responses: {
        201: Json<S["RecipeItem"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/recipes/export": {
    get: {
      responses: {
        200: Json<S["RecipeExport"]>
      }
    }
  }
  "/api/v2/recipes/import": {
    post: {
      requestBody: Json<S["RecipeImportRequest"]>
      responses: {
        200: Json<S["RecipeImportResult"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/recipes/{recipe_id}": {
    get: {
      parameters: { path: { recipe_id: string } }
      responses: {
        200: R["RecipeItem200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
    delete: {
      parameters: { path: { recipe_id: string } }
      responses: {
        204: R["Status204"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
    patch: {
      parameters: { path: { recipe_id: string } }
      requestBody: Json<S["RecipeUpdate"]>
      responses: {
        200: R["RecipeItem200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/recipes/{recipe_id}/apply": {
    post: {
      parameters: { path: { recipe_id: string } }
      requestBody: Json<S["RecipeApplyRequest"]>
      responses: {
        200: Json<S["RecipeApplyResult"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/chains": {
    get: {
      parameters: { query?: { status?: string | null; cursor?: string | null; limit?: number } }
      responses: {
        200: Json<S["Page_JobChainModel_"]>
        422: R["HTTPValidationError422"]
      }
    }
    post: {
      parameters: { header?: { "idempotency-key"?: string | null } }
      requestBody: Json<S["ChainCreateRequest"]>
      responses: {
        201: Json<S["JobChainModel"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/chains/preview": {
    post: {
      requestBody: Json<S["ChainPreviewRequest"]>
      responses: {
        200: Json<S["ChainPreviewResult"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/chains/templates": {
    get: {
      responses: {
        200: Json<S["Items_ChainTemplateModel_"]>
      }
    }
    post: {
      requestBody: Json<S["ChainTemplateCreate"]>
      responses: {
        201: Json<S["ChainTemplateModel"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/chains/templates/{template_id}": {
    get: {
      parameters: { path: { template_id: string } }
      responses: {
        200: Json<S["ChainTemplateModel"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
    delete: {
      parameters: { path: { template_id: string } }
      responses: {
        204: R["Status204"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/chains/{chain_id}": {
    get: {
      parameters: { path: { chain_id: string } }
      responses: {
        200: R["JobChainModel200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
    delete: {
      parameters: { path: { chain_id: string } }
      responses: {
        204: R["Status204"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/chains/{chain_id}/rerun": {
    post: {
      parameters: { path: { chain_id: string } }
      requestBody?: Json<S["ChainRerunRequest"] | null>
      responses: {
        200: R["JobChainModel200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/chains/{chain_id}/pause": {
    post: {
      parameters: { path: { chain_id: string } }
      responses: {
        200: R["JobChainModel200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/chains/{chain_id}/resume": {
    post: {
      parameters: { path: { chain_id: string } }
      responses: {
        200: R["JobChainModel200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/chains/{chain_id}/cancel": {
    post: {
      parameters: { path: { chain_id: string } }
      responses: {
        200: R["JobChainModel200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/workers": {
    get: {
      responses: {
        200: Json<S["WorkersResponse"]>
      }
    }
  }
  "/api/v2/workers/{worker_id}": {
    get: {
      parameters: { path: { worker_id: string } }
      responses: {
        200: Json<S["WorkerStatusModel"]>
        404: R["Detail404"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/workers/{worker_id}/restart": {
    post: {
      parameters: { path: { worker_id: string } }
      responses: {
        200: Json<S["WorkerRestartResponse"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/config": {
    get: {
      responses: {
        200: Json<S["PromptToolsConfig"]>
      }
    }
  }
  "/api/v2/prompt-tools/complete": {
    get: {
      parameters: { query?: { mode?: "tag" | "lora" | "embedding" | "chant" | "network" | "wildcard" | "wildcard-value"; q?: string; negative?: boolean; limit?: number | null; wildcard?: string | null } }
      responses: {
        200: Json<S["Items_PromptCompletionItem_"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/usage": {
    post: {
      requestBody: Json<S["PromptUsageRecord"]>
      responses: {
        200: R["Ok200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
    delete: {
      parameters: { query: { name: string; type?: "tag" | "extra" | "lora" | "embedding" | "chant" | "wildcard" | "wildcard-value" } }
      responses: {
        200: R["Ok200"]
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/lookup": {
    post: {
      requestBody: Json<S["PromptTagLookupRequest"]>
      responses: {
        200: Json<S["PromptTagLookup"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/refresh": {
    post: {
      responses: {
        200: R["Ok200"]
      }
    }
  }
  "/api/v2/prompt-tools/translate": {
    post: {
      requestBody: Json<S["PromptTranslateRequest"]>
      responses: {
        200: Json<S["PromptTranslation"]>
        404: R["Detail404"]
        409: R["Detail409"]
        413: R["Detail413"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
        502: R["Detail502"]
      }
    }
  }
  "/api/v2/prompt-tools/generate": {
    post: {
      requestBody: Json<S["PromptGenerateRequest"]>
      responses: {
        200: Json<S["PromptGenerated"]>
        404: R["Detail404"]
        409: R["Detail409"]
        413: R["Detail413"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
        502: R["Detail502"]
      }
    }
  }
  "/api/v2/prompt-tools/upsample": {
    post: {
      requestBody: Json<S["PromptUpsampleRequest"]>
      responses: {
        200: Json<S["PromptUpsampled"]>
        404: R["Detail404"]
        409: R["Detail409"]
        413: R["Detail413"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
        502: R["Detail502"]
      }
    }
  }
  "/api/v2/prompt-tools/translation-key": {
    put: {
      requestBody: Json<S["PromptTranslationKey"]>
      responses: {
        200: Json<S["PromptTranslationKeyState"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/groups": {
    get: {
      parameters: { query?: { locale?: string | null } }
      responses: {
        200: Json<S["PromptTagGroups"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/history": {
    get: {
      parameters: { query?: { q?: string | null; field?: "prompt" | "negative" | null; tab?: string | null; cursor?: string | null; limit?: number } }
      responses: {
        200: Json<S["Page_PromptHistoryItem_"]>
        422: R["HTTPValidationError422"]
      }
    }
    post: {
      requestBody: Json<S["PromptHistoryCreate"]>
      responses: {
        201: Json<S["PromptHistoryItem"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
    delete: {
      parameters: { query?: { keep_named?: boolean } }
      responses: {
        200: Json<S["PromptHistoryCleared"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/history/{entry_id}": {
    delete: {
      parameters: { query?: { field?: "prompt" | "negative" | null }; path: { entry_id: string } }
      responses: {
        200: Json<S["PromptHistoryRemoved"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
    patch: {
      parameters: { path: { entry_id: string } }
      requestBody: Json<S["PromptHistoryPatch"]>
      responses: {
        200: Json<S["PromptHistoryItem"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/collections": {
    get: {
      responses: {
        200: Json<S["PromptCollection"][]>
      }
    }
    post: {
      requestBody: Json<S["PromptCollectionCreate"]>
      responses: {
        201: Json<S["PromptCollection"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/collections/{collection_id}": {
    delete: {
      parameters: { path: { collection_id: string } }
      responses: {
        200: R["Ok200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
    patch: {
      parameters: { path: { collection_id: string } }
      requestBody: Json<S["PromptCollectionCreate"]>
      responses: {
        200: R["Ok200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/favorites": {
    get: {
      parameters: { query?: { collection?: string | null; kind?: ("prompt" | "negative" | "tags")[] | null; q?: string | null; cursor?: string | null; limit?: number } }
      responses: {
        200: Json<S["Page_PromptFavorite_"]>
        422: R["HTTPValidationError422"]
      }
    }
    post: {
      requestBody: Json<S["PromptFavoriteCreate"]>
      responses: {
        201: Json<S["PromptFavorite"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/favorites/{favorite_id}": {
    delete: {
      parameters: { path: { favorite_id: string } }
      responses: {
        200: R["Ok200"]
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["DetailOrHTTPValidationError422"]
      }
    }
    patch: {
      parameters: { path: { favorite_id: string } }
      requestBody: Json<S["PromptFavoritePatch"]>
      responses: {
        200: Json<S["PromptFavorite"]>
        404: R["Detail404"]
        409: R["Detail409"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/api/v2/prompt-tools/favorites-export": {
    get: {
      responses: {
        200: Json<S["PromptFavoritesExport"]>
      }
    }
  }
  "/api/v2/prompt-tools/favorites-import": {
    post: {
      requestBody: Json<S["PromptFavoritesExport"]>
      responses: {
        200: R["ScanResult200"]
        404: R["Detail404"]
        409: R["Detail409"]
        413: R["Detail413"]
        422: R["ValidationErrorBodyOrHTTPValidationError422"]
      }
    }
  }
  "/internal/ping": {
    get: {
      responses: {
        200: Json<Record<string, unknown>>
      }
    }
  }
  "/internal/quicksettings-hint": {
    get: {
      responses: {
        200: Json<Record<string, string>[]>
      }
    }
  }
  "/internal/profile-startup": {
    get: {
      responses: {
        200: Json<unknown>
      }
    }
  }
  "/internal/sysinfo": {
    get: {
      responses: {
        200: R["Response200"]
      }
    }
  }
  "/internal/sysinfo-download": {
    get: {
      responses: {
        200: R["Response200"]
      }
    }
  }
  "/internal/pending-tasks": {
    get: {
      responses: {
        200: R["Response200"]
      }
    }
  }
  "/internal/progress": {
    post: {
      requestBody: Json<S["ProgressRequest"]>
      responses: {
        200: Json<S["ProgressResponse"]>
        422: R["HTTPValidationError422"]
      }
    }
  }
}

export interface components {
  schemas: {
    ActionRequest: {
      tab?: string | null
      values: Record<string, unknown>
      core?: Record<string, unknown> | null
      scripts?: Record<string, Record<string, unknown>> | null
      [key: string]: unknown
    }
    AdoptPatch: {
      core: Record<string, unknown>
      scripts: Record<string, Record<string, unknown>>
      raw_params: Record<string, unknown>
    }
    AdviceItem: {
      code: string
      severity: "info" | "warning" | "error"
      message: string
      patch?: Record<string, unknown> | null
      action_label?: string | null
      template?: string | null
      params?: Record<string, string | string[]> | null
    }
    ArchCount: {
      id: string
      count: number
    }
    AssetLineage: {
      file_id: string
      item?: S["LineageNode"] | null
      ancestors: S["LineageNode"][]
      siblings: S["LineageNode"][]
      descendants: S["LineageNode"][]
    }
    AuthStatus: {
      required: boolean
      user?: string | null
      source_url: string
    }
    BoardCreate: {
      name: string
      description: string
      color?: string | null
    }
    BoardItem: {
      id: string
      name: string
      description: string
      color?: string | null
      item_count: number
      cover_file_id?: string | null
      created_at: string
      updated_at: string
    }
    BoardItemsRequest: {
      file_ids: string[]
    }
    BoardItemsResult: {
      board_id: string
      count: number
    }
    BoardUpdate: {
      name?: string | null
      description?: string | null
      color?: string | null
    }
    Bootstrap: {
      version: string
      features: string[]
      tabs: string[]
      pages: S["PageInfo"][]
      locales: S["LocaleInfo"][]
      locale?: string | null
      options: Record<string, unknown>
      models: S["ModelsSummary"]
      not_ported: S["NotPorted"][]
      auth: S["AuthStatus"]
      queue: S["QueueStatus"]
      user_assets: string[]
    }
    ChainCreateRequest: {
      name: string
      stages: S["StageSpecModel"][]
      run_now: boolean
      priority: number
      model_fingerprint?: string | null
    }
    ChainPreviewRequest: {
      stages: S["StageSpecModel"][]
      model_fingerprint?: string | null
      chain_id?: string | null
      from_stage?: number | null
    }
    ChainPreviewResult: {
      stages: S["StageCachePlan"][]
    }
    ChainRerunRequest: {
      stages?: S["StageSpecModel"][] | null
      from_stage?: number | null
      force_stages: number[]
      model_fingerprint?: string | null
    }
    ChainTemplateCreate: {
      name: string
      description: string
      model_family?: string | null
      stages: S["StageSpecModel"][]
      tags: string[]
    }
    ChainTemplateModel: {
      id: string
      name: string
      description: string
      model_family?: string | null
      stages: S["StageSpecModel"][]
      tags: string[]
      created_at: string
      updated_at: string
    }
    ClearHistoryRequest: {
      keep_starred: boolean
    }
    CompareRequest: {
      id_a?: string | null
      id_b?: string | null
      infotext_a?: string | null
      infotext_b?: string | null
    }
    CompareResult: {
      id_a?: string | null
      id_b?: string | null
      infotext_a: string
      infotext_b: string
      identical: boolean
      prompt_diff: S["PromptTokenDiff"]
      negative_diff: S["PromptTokenDiff"]
      core_diffs: S["CoreParamDiff"][]
      all_core: S["CoreParamSummary"][]
      lora_diffs: S["LoraDiff"][]
      extension_diffs: S["ExtensionParamDiff"][]
      adopt_b_patch: S["AdoptPatch"]
      adopt_a_patch: S["AdoptPatch"]
    }
    ConfigStateDetail: {
      id: string
      name: string
      created_at?: string | null
      webui_commit?: string | null
      extensions: number
      webui: S["ConfigStateWebui"]
      items: S["ConfigStateExtension"][]
    }
    ConfigStateExtension: {
      name: string
      builtin: boolean
      saved?: S["ExtensionRepoState"] | null
      current?: S["ExtensionRepoState"] | null
    }
    ConfigStateInfo: {
      id: string
      name: string
      created_at?: string | null
      webui_commit?: string | null
      extensions: number
    }
    ConfigStateRestore: {
      what: "extensions"
    }
    ConfigStateSave: {
      name: string
    }
    ConfigStateWebui: {
      saved: S["RepoState"]
      current: S["RepoState"]
    }
    CoreParamDiff: {
      a?: unknown
      b?: unknown
      kind: "changed" | "added" | "removed"
      key: string
      field?: string | null
    }
    CoreParamSummary: {
      key: string
      a?: unknown
      b?: unknown
      changed: boolean
    }
    Count: {
      count: number
    }
    DatasetTag: {
      tag: string
      count: number
    }
    DeleteOutputsRequest: {
      ids: string[]
      delete_files: boolean
    }
    Detail: {
      detail: string
      template?: string | null
      params?: Record<string, string | string[]> | null
    }
    DisabledScriptInfo: {
      kind: string
      id: string
      title: string
      tab?: string | null
      reason?: string | null
    }
    ErrorItem: {
      message: string
      template?: string | null
      params?: Record<string, string | string[]> | null
      owner?: string | null
      param?: string | null
    }
    ExtensionCheckRequest: {
      names?: string[] | null
    }
    ExtensionDiagnosticItem: {
      name: string
      enabled: boolean
      builtin: boolean
      health: "healthy" | "degraded" | "error" | "disabled"
      load_time_ms?: number | null
      hook_warnings: number
      hook_errors: number
      action_errors: number
      action_timeouts: number
      last_error?: string | null
      last_error_at?: string | null
      recent_errors: S["ExtensionErrorEntry"][]
      manifest_status: "valid" | "missing" | "invalid" | "incompatible"
      manifest?: S["ExtensionManifestModel"] | null
      manifest_errors: string[]
      manifest_error_details: S["TranslatableMessage"][]
      manifest_warnings: string[]
      disabled_scripts: S["DisabledScriptInfo"][]
    }
    ExtensionDiagnosticsResponse: {
      api_version: string
      schema_version: number
      summary: S["ExtensionDiagnosticsSummary"]
      items: S["ExtensionDiagnosticItem"][]
    }
    ExtensionDiagnosticsSummary: {
      total: number
      healthy: number
      degraded: number
      error: number
      disabled: number
      with_manifest: number
    }
    ExtensionErrorEntry: {
      kind: string
      message: string
      timestamp?: string | null
    }
    ExtensionIndex: {
      url: string
      fetched_at?: string | null
      items: S["IndexEntry"][]
      tags: Record<string, string>
    }
    ExtensionInfo: {
      name: string
      enabled: boolean
      builtin: boolean
      remote?: string | null
      remote_url?: string | null
      branch?: string | null
      version?: string | null
      commit_hash?: string | null
      commit_url?: string | null
      commit_date?: string | null
      status?: string | null
      can_update: boolean
    }
    ExtensionInstallRequest: {
      url: string
      branch?: string | null
      dirname?: string | null
    }
    ExtensionList: {
      items: S["ExtensionInfo"][]
      disable_all: "none" | "extra" | "all" | string
      access: boolean
      restartable: boolean
      disabled_by?: string | null
      index_url: string
    }
    ExtensionManifestModel: {
      name?: string | null
      version?: string | null
      api_version: string
      min_remi_version?: string | null
      requires_capabilities: string[]
      requires_widgets: string[]
      license?: string | null
      homepage?: string | null
      description?: string | null
      author?: string | null
    }
    ExtensionParamDiff: {
      a?: unknown
      b?: unknown
      kind: "changed" | "added" | "removed"
      group: string
      key: string
    }
    ExtensionRepoState: {
      remote?: string | null
      branch?: string | null
      commit_hash?: string | null
      commit_url?: string | null
      commit_date?: string | null
      enabled: boolean
    }
    ExtensionUpdateRequest: {
      names: string[]
    }
    ExtensionsPatch: {
      disabled?: string[] | null
      disable_all?: "none" | "extra" | "all" | null
    }
    FacetCount: {
      name: string
      count: number
    }
    FileIdRequest: {
      file_id: string
    }
    GalleryFacets: {
      models: S["FacetCount"][]
      categories: S["FacetCount"][]
      folders: S["FacetCount"][]
      oldest?: string | null
      newest?: string | null
      total: number
      starred: number
    }
    GalleryItem: {
      id: string
      name: string
      width?: number | null
      height?: number | null
      size: number
      mime: string
      created_at: string
      job_id?: string | null
      tab?: string | null
      category: "txt2img" | "img2img" | "extras" | "grids" | "saved" | "other"
      model?: string | null
      starred: boolean
      folder?: string | null
      infotext?: string | null
    }
    HTTPValidationError: {
      detail?: S["ValidationError"][]
    }
    HashProgress: {
      running: boolean
      done: number
      total: number
      failed: string[]
      current: string[]
      finished_at?: string | null
    }
    HashRequest: {
      threads: number
    }
    IdsRequest: {
      ids: string[]
    }
    ImageInfo: {
      infotext?: string | null
      items: Record<string, string>
      parsed?: S["InfotextParsed"] | null
    }
    ImageInfoRequest: {
      file_id: string
      tab?: "txt2img" | "img2img" | "extras" | null
    }
    ImageMetadata: {
      name: string
      format?: string | null
      mode: string
      width: number
      height: number
      size: number
      infotext?: string | null
      params: Record<string, string>
      entries: S["MetadataEntry"][]
      chunks: S["PngChunk"][]
    }
    ImportItem: {
      source_id: string
      title: string
      outcome: "queued" | "history" | "refused" | "invalid" | "skipped" | "error"
      job_id?: string | null
      notes: S["Note"][]
    }
    ImportReport: {
      source: "agent-scheduler" | "prompt-queue"
      path?: string | null
      total: number
      queued: number
      history: number
      refused: number
      invalid: number
      skipped: number
      errors: number
      paused: boolean
      items: S["ImportItem"][]
    }
    ImportSourceInfo: {
      id: "agent-scheduler" | "prompt-queue"
      label: string
      available: boolean
      count: number
      path?: string | null
    }
    IndexEntry: {
      name: string
      url: string
      description: string
      tags: string[]
      added?: string | null
      created_at?: string | null
      commit_time?: string | null
      stars: number
      order: number
      installed: boolean
    }
    InfotextParsed: {
      tab: "txt2img" | "img2img" | "extras"
      core: Record<string, unknown>
      scripts: Record<string, Record<string, unknown>>
      params: Record<string, unknown>
      problems: S["ErrorItem"][]
    }
    InfotextRequest: {
      text: string
      tab?: "txt2img" | "img2img" | "extras" | null
    }
    InterruptRequest: {
      clear_queue: boolean
    }
    Items_BoardItem_: {
      items: S["BoardItem"][]
    }
    Items_ChainTemplateModel_: {
      items: S["ChainTemplateModel"][]
    }
    Items_PromptCompletionItem_: {
      items: S["PromptCompletionItem"][]
    }
    Job: {
      id: string
      seq: number
      tab: "txt2img" | "img2img" | "extras"
      status: "queued" | "running" | "completed" | "failed" | "cancelled" | "interrupted"
      created_at: string
      started_at?: string | null
      finished_at?: string | null
      progress?: S["JobProgress"] | null
      outputs: S["JobOutput"][]
      error?: string | null
      errors?: S["ErrorItem"][] | null
      summary?: string | null
      priority: number
      forever: boolean
      retry_of?: string | null
      infotext?: string | null
      starred: boolean
      replayable: boolean
      name?: string | null
      source?: string | null
      notes: S["Note"][]
      warnings: S["Note"][]
    }
    JobChainModel: {
      id: string
      name: string
      status: "queued" | "running" | "paused" | "completed" | "failed" | "cancelled"
      current_stage: number
      total_stages: number
      stages: S["StageRunModel"][]
      created_at: string
      updated_at: string
      started_at?: string | null
      finished_at?: string | null
      error?: string | null
    }
    JobCreated: {
      job_id: string
      job_ids: string[]
      seq: number
    }
    JobDetail: {
      id: string
      seq: number
      tab: "txt2img" | "img2img" | "extras"
      status: "queued" | "running" | "completed" | "failed" | "cancelled" | "interrupted"
      created_at: string
      started_at?: string | null
      finished_at?: string | null
      progress?: S["JobProgress"] | null
      outputs: S["JobOutput"][]
      error?: string | null
      errors?: S["ErrorItem"][] | null
      summary?: string | null
      priority: number
      forever: boolean
      retry_of?: string | null
      infotext?: string | null
      starred: boolean
      replayable: boolean
      name?: string | null
      source?: string | null
      notes: S["Note"][]
      warnings: S["Note"][]
      core: Record<string, unknown>
      scripts: Record<string, unknown>
      layout_hash: string
      schema_version: number
      opaque?: S["OpaqueArgs"] | null
    }
    JobOutput: {
      id: string
      kind: "image" | "video" | "file" | "text" | "json"
      width?: number | null
      height?: number | null
      infotext?: string | null
      role?: "grid" | "extra" | null
      missing?: boolean | null
    }
    JobParams: {
      core: Record<string, unknown>
      scripts: Record<string, unknown>
    }
    JobPatch: {
      priority?: number | null
      forever?: boolean | null
    }
    JobProgress: {
      step: number
      steps: number
      eta?: number | null
      job_no: number
      job_count: number
      progress?: number | null
      text?: string | null
    }
    JobRequest: {
      tab: "txt2img" | "img2img" | "extras"
      core: Record<string, unknown>
      scripts: Record<string, unknown>
      priority: number
      repeat: number
      forever: boolean
      upscale_from?: string | null
      mlx_model?: "schnell" | "dev" | null
    }
    LicenseEntry: {
      id: string
      name: string
      url?: string | null
      description: string
      license_url?: string | null
    }
    LicenseGroup: {
      title: string
      items: S["LicenseEntry"][]
    }
    Licenses: {
      groups: S["LicenseGroup"][]
    }
    LineageNode: {
      file_id: string
      relation: string
      depth: number
      job_id?: string | null
      chain_id?: string | null
      stage_index?: number | null
      name?: string | null
      width?: number | null
      height?: number | null
      tab?: string | null
      model?: string | null
      created_at?: string | null
      exists: boolean
    }
    LoadedModels: {
      checkpoint?: string | null
      items: S["LoadedWeights"][]
    }
    LoadedWeights: {
      name: string
      memory_mb?: number | null
      device?: string | null
    }
    LocaleInfo: {
      id: string
      name: string
    }
    LoginRequest: {
      username: string
      password: string
    }
    LoraDiff: {
      a?: unknown
      b?: unknown
      kind: "changed" | "added" | "removed"
      name: string
    }
    MetadataEntry: {
      group: string
      key: string
      value: string
      kind: "text" | "number" | "binary"
    }
    MlxEnvironmentModel: {
      available: boolean
      platform_supported: boolean
      mlx_version?: string | null
      mflux_version?: string | null
      unified_memory_mb?: number | null
      supported_families: string[]
      reason?: string | null
    }
    ModelRef: {
      name: string
      title?: string | null
      hash?: string | null
      arch?: string | null
      size?: number | null
    }
    ModelReloadRequest: {
      force: boolean
    }
    Models: {
      checkpoints: S["ModelRef"][]
      vae: S["ModelRef"][]
      text_encoders: S["ModelRef"][]
      modules: S["ModelRef"][]
      samplers: S["SamplerInfo"][]
      schedulers: S["SchedulerInfo"][]
      upscalers: S["UpscalerInfo"][]
      styles: S["PromptStyle"][]
      unet_dtypes: string[]
      presets: string[]
    }
    ModelsSummary: {
      checkpoint?: string | null
      vae?: string | null
      text_encoders: string[]
      modules: string[]
      preset?: string | null
      unet_dtype?: string | null
    }
    MoveRequest: {
      id: string
      after?: string | null
      before?: string | null
      priority?: number | null
    }
    NetworkFacets: {
      kind: string
      total: number
      folder_total: number
      count: number
      folders: S["NetworkFolder"][]
      archs: S["ArchCount"][]
      current_arch?: string | null
    }
    NetworkFolder: {
      path: string
      name: string
      count: number
      children: S["NetworkFolder"][]
    }
    NetworkItem: {
      name: string
      title: string
      kind: string
      path: string
      folder: string
      preview?: string | null
      preview_type?: "image" | "video" | null
      placeholder?: string | null
      description?: string | null
      prompt?: string | null
      negative_prompt?: string | null
      activation_text?: string | null
      preferred_weight?: number | null
      negative_text?: string | null
      tags: string[]
      preferred_modules: string[]
      search_terms: string[]
      hash?: string | null
      alias?: string | null
      sd_version?: string | null
      arch?: string | null
      subtype?: string | null
      value?: string | null
      mtime?: number | null
      created?: number | null
      size?: number | null
      editable: boolean
      hidden: boolean
    }
    NetworkKind: {
      id: string
      title: string
      action: "prompt" | "checkpoint" | "module" | "none"
      negative: boolean
      fields: string[]
      builtin: boolean
    }
    NetworkMeta: {
      name: string
      title: string
      kind: string
      path: string
      folder: string
      preview?: string | null
      preview_type?: "image" | "video" | null
      placeholder?: string | null
      description?: string | null
      prompt?: string | null
      negative_prompt?: string | null
      activation_text?: string | null
      preferred_weight?: number | null
      negative_text?: string | null
      tags: string[]
      preferred_modules: string[]
      search_terms: string[]
      hash?: string | null
      alias?: string | null
      sd_version?: string | null
      arch?: string | null
      subtype?: string | null
      value?: string | null
      mtime?: number | null
      created?: number | null
      size?: number | null
      editable: boolean
      hidden: boolean
      metadata: Record<string, unknown>
      user_metadata: Record<string, unknown>
      training: Record<string, unknown>
      dataset_tags: S["DatasetTag"][]
    }
    NotPorted: {
      kind: "script" | "extras"
      id: string
      title: string
      tab?: string | null
      extension?: string | null
      status: "disabled"
      reason?: string | null
    }
    Note: {
      message: string
      values: Record<string, string | number | string[]>
    }
    Ok: {
      ok: boolean
      message?: string | null
    }
    OpaqueArgs: {
      count: number
      preview: string[]
    }
    OpenFolderRequest: {
      folder: "txt2img" | "img2img" | "extras" | "grids" | "save"
    }
    OutputItem: {
      id: string
      kind: "image" | "video" | "file"
      name: string
      width?: number | null
      height?: number | null
      infotext?: string | null
      created_at: string
      job_id?: string | null
      tab?: string | null
    }
    PageInfo: {
      id: string
      title: string
      icon?: string | null
      widget?: string | null
    }
    PageSchema: {
      version: number
      id: string
      title: string
      icon?: string | null
      owner: string
      widget?: string | null
      layout?: Record<string, unknown> | null
      defaults: Record<string, unknown>
      [key: string]: unknown
    }
    Page_GalleryItem_: {
      items: S["GalleryItem"][]
      next_cursor?: string | null
      total?: number | null
    }
    Page_JobChainModel_: {
      items: S["JobChainModel"][]
      next_cursor?: string | null
      total?: number | null
    }
    Page_Job_: {
      items: S["Job"][]
      next_cursor?: string | null
      total?: number | null
    }
    Page_NetworkItem_: {
      items: S["NetworkItem"][]
      next_cursor?: string | null
      total?: number | null
    }
    Page_OutputItem_: {
      items: S["OutputItem"][]
      next_cursor?: string | null
      total?: number | null
    }
    Page_PromptFavorite_: {
      items: S["PromptFavorite"][]
      next_cursor?: string | null
      total?: number | null
    }
    Page_PromptHistoryItem_: {
      items: S["PromptHistoryItem"][]
      next_cursor?: string | null
      total?: number | null
    }
    PngChunk: {
      type: string
      length: number
      count: number
      key?: string | null
    }
    PresetList: {
      anima: string[]
      forge: string[]
      current?: string | null
    }
    ProgressRequest: {
      id_task?: string
      id_live_preview: number
      live_preview: boolean
    }
    ProgressResponse: {
      active: boolean
      queued: boolean
      completed: boolean
      progress?: number | null
      eta?: number | null
      live_preview?: string | null
      id_live_preview?: number | null
      textinfo?: string | null
    }
    PromptCollection: {
      id: string | null
      name: string
      created: number
      count: number
    }
    PromptCollectionCreate: {
      name: string
    }
    PromptCompletionItem: {
      type: "tag" | "extra" | "lora" | "embedding" | "chant" | "wildcard" | "wildcard-value"
      text: string
      label?: string | null
      category?: number | null
      count?: number | null
      alias?: string | null
      translation?: string | null
      meta?: string | null
      weight?: number | null
      keywords?: string | null
      preview?: string | null
      description?: string | null
      uses?: number | null
    }
    PromptFavorite: {
      id: string
      collection_id: string | null
      kind: "prompt" | "negative" | "tags"
      text: string
      name: string
      created: number
      position: number
    }
    PromptFavoriteCreate: {
      text: string
      kind: "prompt" | "negative" | "tags"
      name: string
      collection_id?: string | null
    }
    PromptFavoritePatch: {
      name?: string | null
      text?: string | null
      collection_id?: string | null
      before?: string | null
    }
    PromptFavoritesExport: {
      version: number
      favorites: Record<string, unknown>[]
    }
    PromptGenerateRequest: {
      description: string
      prompt: string
      negative: boolean
    }
    PromptGenerated: {
      prompt: string
    }
    PromptGroupTag: {
      tag: string
      label?: string | null
    }
    PromptHistoryCleared: {
      removed: number
    }
    PromptHistoryCreate: {
      prompt: string
      negative_prompt: string
      tab: string
    }
    PromptHistoryItem: {
      id: string
      tab: string
      prompt: string
      negative_prompt: string
      name: string
      created: number
      last_used: number
      uses: number
    }
    PromptHistoryPatch: {
      name: string
      field?: "prompt" | "negative" | null
    }
    PromptHistoryRemoved: {
      ok: boolean
      removed: number
    }
    PromptStyle: {
      name: string
      prompt: string
      negative_prompt: string
    }
    PromptTagCategory: {
      name: string
      groups: S["PromptTagGroup"][]
    }
    PromptTagGroup: {
      name: string
      color?: string | null
      tags: S["PromptGroupTag"][]
    }
    PromptTagGroups: {
      categories: S["PromptTagCategory"][]
    }
    PromptTagInfo: {
      category?: number | null
      count?: number | null
      translation?: string | null
    }
    PromptTagLookup: {
      tags: Record<string, S["PromptTagInfo"]>
    }
    PromptTagLookupRequest: {
      tags: string[]
    }
    PromptTokenDiff: {
      a: string
      b: string
      added: string[]
      removed: string[]
      unchanged: string[]
    }
    PromptToolsConfig: {
      tags: S["PromptToolsTagSettings"]
      tools: S["PromptToolsToolSettings"]
    }
    PromptToolsTagSettings: {
      enabled: boolean
      negative: boolean
      txt2img: boolean
      img2img: boolean
      third_party: boolean
      delay: number
      only_alias: boolean
      source: string
      max_results: number
      loras: boolean
      embeddings: boolean
      chants: boolean
      wildcards: boolean
      wildcard_mode: string
      replace_underscores: boolean
      underscore_exclusions: string[]
      escape_parentheses: boolean
      append_comma: boolean
      append_space: boolean
      always_space_at_end: boolean
      keywords: boolean
      keyword_location: string
      artist_prefix: boolean
      previews: boolean
      wiki_links: boolean
      network_separator: string
      default_weight: number
    }
    PromptToolsToolSettings: {
      enabled: boolean
      history: boolean
      groups: boolean
      translation?: string | null
      translation_provider: string
      translation_key: boolean
      generate: boolean
      language: string
      comments: boolean
      toolbar: "All prompt fields" | "Main prompts only"
    }
    PromptTranslateRequest: {
      texts: string[]
      target: string
    }
    PromptTranslation: {
      provider: string
      translations: (string | null)[]
    }
    PromptTranslationKey: {
      key: string
    }
    PromptTranslationKeyState: {
      configured: boolean
    }
    PromptUpsampleRequest: {
      prompt: string
      model_family?: string | null
      reference_file_ids: string[]
      reference_images: string[]
      aspect_ratio?: string | null
      bbox_draft?: Record<string, unknown>[] | null
      mode: string
      local_model_path?: string | null
      current: string
      negative: boolean
      instructions: string
      temperature: number
      max_tokens: number
    }
    PromptUpsampled: {
      prompt: string
      original_prompt: string
      model_family: string
      mode: string
      backend: string
      used_reference_count: number
      aspect_ratio?: string | null
      layout_rows?: Record<string, unknown>[] | null
      vgl_json?: Record<string, unknown> | null
      warnings: S["TranslatableMessage"][]
    }
    PromptUsageRecord: {
      name: string
      type: "tag" | "extra" | "lora" | "embedding" | "chant" | "wildcard" | "wildcard-value"
      negative: boolean
    }
    QueueStatus: {
      size: number
      paused: boolean
      running?: string | null
    }
    RecipeApplyRequest: {
      tab?: "txt2img" | "img2img" | "extras" | null
      core: Record<string, unknown>
      scripts: Record<string, Record<string, unknown>>
      check_conflicts: boolean
    }
    RecipeApplyResult: {
      recipe: S["RecipeItem"]
      tab: "txt2img" | "img2img" | "extras"
      patch: Record<string, unknown>
      core: Record<string, unknown>
      scripts: Record<string, Record<string, unknown>>
      conflicts: Record<string, unknown>
      warnings: string[]
      warning_notes: S["Note"][]
    }
    RecipeCreate: {
      name: string
      description: string
      model_family?: string | null
      capabilities: string[]
      tab: "txt2img" | "img2img" | "extras"
      core_patch: Record<string, unknown>
      scripts_patch: Record<string, Record<string, unknown>>
      tags: string[]
    }
    RecipeExport: {
      version: number
      recipes: Record<string, unknown>[]
    }
    RecipeImportRequest: {
      version: number
      recipes: Record<string, unknown>[]
      overwrite: boolean
    }
    RecipeImportResult: {
      added: number
      updated: number
      skipped: number
      items: S["RecipeItem"][]
    }
    RecipeItem: {
      id: string
      name: string
      description: string
      model_family?: string | null
      capabilities: string[]
      tab: "txt2img" | "img2img" | "extras"
      core_patch: Record<string, unknown>
      scripts_patch: Record<string, Record<string, unknown>>
      tags: string[]
      created_at: string
      updated_at: string
    }
    RecipeList: {
      items: S["RecipeItem"][]
      total: number
    }
    RecipeUpdate: {
      name?: string | null
      description?: string | null
      model_family?: string | null
      capabilities?: string[] | null
      tab?: "txt2img" | "img2img" | "extras" | null
      core_patch?: Record<string, unknown> | null
      scripts_patch?: Record<string, Record<string, unknown>> | null
      tags?: string[] | null
    }
    ReleaseInfo: {
      version: string
      stage: string
      label: string
      channel: "stable" | "nightly" | "dev" | "unknown"
      commit?: string | null
      build?: string | null
    }
    ReorderRequest: {
      order: string[]
    }
    RepoState: {
      remote?: string | null
      branch?: string | null
      commit_hash?: string | null
      commit_url?: string | null
      commit_date?: string | null
    }
    RestoreResult: {
      reload: boolean
    }
    RulesRequest: {
      tab: "txt2img" | "img2img"
      core: Record<string, unknown>
      scripts: Record<string, Record<string, unknown>>
      selected?: string | null
    }
    SamplerInfo: {
      name: string
      aliases: string[]
    }
    SaveRequest: {
      ids: string[]
      zip: boolean
    }
    SaveResult: {
      saved: string[]
      zip?: string | null
    }
    ScanResult: {
      added: number
    }
    SchedulerInfo: {
      name: string
      label?: string | null
    }
    ServerStatus: {
      restartable: boolean
      extension_access: boolean
      settings_frozen: boolean
      model_loaded?: string | null
      model_hash?: string | null
      version: string
      release: S["ReleaseInfo"]
    }
    SettingsSchema: {
      version: number
      categories: Record<string, unknown>[]
      quicksettings: string[]
      values: Record<string, unknown>
      defaults: Record<string, unknown>
    }
    StageCachePlan: {
      index: number
      kind: "prompt_upsample" | "generate" | "refine" | "finish"
      name: string
      enabled: boolean
      stage_hash: string
      cache_hit: boolean
      cached_outputs: string[]
      cached_prompt?: string | null
    }
    StageRunModel: {
      index: number
      kind: "prompt_upsample" | "generate" | "refine" | "finish"
      name: string
      enabled: boolean
      tab: string
      core: Record<string, unknown>
      scripts: Record<string, unknown>
      config: Record<string, unknown>
      status: "pending" | "running" | "cached" | "completed" | "failed" | "skipped" | "cancelled"
      stage_hash?: string | null
      cached: boolean
      job_id?: string | null
      output_file_ids: string[]
      output_prompt?: string | null
      infotext?: string | null
      error?: string | null
      started_at?: string | null
      finished_at?: string | null
    }
    StageSpecModel: {
      index?: number | null
      kind: "prompt_upsample" | "generate" | "refine" | "finish"
      name: string
      enabled: boolean
      tab: string
      core: Record<string, unknown>
      scripts: Record<string, unknown>
      config: Record<string, unknown>
    }
    StarOutputsRequest: {
      ids: string[]
      starred: boolean
    }
    StarRequest: {
      ids: string[]
      starred: boolean
    }
    StyleBody: {
      prompt: string
      negative_prompt: string
    }
    StylesApplied: {
      prompt: string
      negative_prompt: string
    }
    StylesApplyRequest: {
      prompt: string
      negative_prompt: string
      styles: string[]
    }
    SysinfoCheck: {
      valid: boolean
    }
    SysinfoCheckRequest: {
      text: string
    }
    TabSchema: {
      version: number
      tab: "txt2img" | "img2img" | "extras"
      core: Record<string, unknown>
      scripts: Record<string, unknown>[]
      conflict_params?: string[] | null
      advice_params?: string[] | null
      capabilities?: Record<string, unknown> | null
      advice?: S["AdviceItem"][] | null
      [key: string]: unknown
    }
    TokenCount: {
      tokens?: number | null
      max_length?: number | null
    }
    TokenCountRequest: {
      text: string
      steps: number
      styles: string[]
      negative: boolean
    }
    TranslatableMessage: {
      message: string
      template?: string | null
      params?: Record<string, string | string[]> | null
    }
    Upload: {
      id: string
      width?: number | null
      height?: number | null
      name: string
      mime: string
      size: number
    }
    UpscalerInfo: {
      name: string
    }
    UserMetadataPatch: {
      user_metadata: Record<string, unknown>
      replace: boolean
    }
    ValidationError: {
      loc: (string | number)[]
      msg: string
      type: string
      input?: unknown
      ctx?: Record<string, unknown>
    }
    ValidationErrorBody: {
      errors: S["ErrorItem"][]
    }
    WorkerRestartResponse: {
      ok: boolean
      dispatch_active: boolean
      note?: string | null
      worker: S["WorkerStatusModel"]
    }
    WorkerStatusModel: {
      worker_id: string
      pid?: number | null
      state: "starting" | "idle" | "busy" | "restarting" | "stopped" | "error" | "unavailable"
      backend: "inprocess" | "forge-pytorch" | "mlx-mflux"
      device: string
      gpu_name?: string | null
      vram_total_mb?: number | null
      vram_free_mb?: number | null
      loaded_model?: string | null
      supported_families: string[]
      quant_formats: string[]
      current_job_id?: string | null
      jobs_completed: number
      jobs_failed: number
      restarts: number
      uptime_s: number
      last_heartbeat?: string | null
    }
    WorkersResponse: {
      mode: "inprocess" | "subprocess" | "pool" | string
      dispatch_active: boolean
      preview: boolean
      note?: string | null
      workers: S["WorkerStatusModel"][]
      mlx: S["MlxEnvironmentModel"]
    }
    ZipResult: {
      id: string
      name: string
      count: number
    }
  }
  responses: {
    Detail404: Json<S["Detail"]>
    Detail409: Json<S["Detail"]>
    HTTPValidationError422: Json<S["HTTPValidationError"]>
    DetailOrHTTPValidationError422: Json<S["Detail"] | S["HTTPValidationError"]>
    ValidationErrorBodyOrHTTPValidationError422: Json<S["ValidationErrorBody"] | S["HTTPValidationError"]>
    Ok200: Json<S["Ok"]>
    Detail403: Json<S["Detail"]>
    Status204: { content?: never }
    DetailOrValidationErrorBodyOrHTTPValidationError422: Json<S["Detail"] | S["ValidationErrorBody"] | S["HTTPValidationError"]>
    QueueStatus200: Json<S["QueueStatus"]>
    Detail502: Json<S["Detail"]>
    JobChainModel200: Json<S["JobChainModel"]>
    Detail413: Json<S["Detail"]>
    Detail415: Json<S["Detail"]>
    Count200: Json<S["Count"]>
    ExtensionList200: Json<S["ExtensionList"]>
    Response200: Json<unknown>
    JobCreated201: Json<S["JobCreated"]>
    Detail409_2: Json<S["Detail"]>
    BoardItem200: Json<S["BoardItem"]>
    BoardItemsResult200: Json<S["BoardItemsResult"]>
    Job200: Json<S["Job"]>
    JobDetail200: Json<S["JobDetail"]>
    NetworkMeta200: Json<S["NetworkMeta"]>
    RecipeItem200: Json<S["RecipeItem"]>
    ScanResult200: Json<S["ScanResult"]>
    SettingsSchema200: Json<S["SettingsSchema"]>
    Status304: { content?: never }
  }
}
