/// <reference types="vitest/config" />
import { existsSync } from "node:fs"
import { readdir, readFile, writeFile } from "node:fs/promises"
import path from "node:path"
import { promisify } from "node:util"
import { brotliCompress, constants as zlib, gzip } from "node:zlib"
import babel from "@rolldown/plugin-babel"
import tailwindcss from "@tailwindcss/vite"
import react, { reactCompilerPreset } from "@vitejs/plugin-react"
import { defineConfig, loadEnv, type Plugin } from "vite"
import { collectNotices, cssImportedPackages, devNotices, formatNotices, runtimeDependencies, vendoredNotices } from "./tools/notices.mjs"
import { STAMP_FILE, sourceStamp } from "./tools/build-stamp.mjs"

// The WebUI server (python launch.py) serves the built app from webui/dist;
// `pnpm dev` proxies its API and WebSocket to that server.
const backend = process.env.REMI_BACKEND ?? "http://127.0.0.1:7860"

/**
 * Mock mode (`pnpm dev:mock`: `--mode mock`, whose .env.mock sets VITE_MOCK=1; or VITE_MOCK=1 in
 * the environment): the API is answered in the browser (src/api/mock);
 * this plugin only serves what the page requests directly: placeholder
 * artwork for /files and /thumbs ids (<img> tags) and an empty user.css
 * (the bootstrap fixture lists one, so the app links it).
 */
function mockFiles(): Plugin {
  return {
    name: "remi-mock-files",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (/^\/api\/v2\/user-assets\/user\.css(?:\?|$)/.test(req.url ?? "")) {
          res.setHeader("Content-Type", "text/css")
          res.setHeader("Cache-Control", "no-store")
          res.end("/* the mock backend's user.css: empty */\n")
          return
        }
        const match = /^\/api\/v2\/(?:files|thumbs)\/([^?]+)/.exec(req.url ?? "")
        if (!match) return next()
        const id = decodeURIComponent(match[1])
        const hue = Number(id.split("-").at(-1)) || [...id].reduce((h, c) => (h * 31 + c.charCodeAt(0)) % 360, 7)
        const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 100 100">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
<stop offset="0" stop-color="hsl(${hue} 70% 62%)"/><stop offset="1" stop-color="hsl(${(hue + 80) % 360} 60% 28%)"/>
</linearGradient></defs><rect width="100" height="100" fill="url(#g)"/>
<circle cx="64" cy="38" r="16" fill="hsl(${(hue + 40) % 360} 90% 85% / .55)"/>
<text x="6" y="94" font-family="system-ui" font-size="5" fill="white" opacity=".8">${id.replace(/[<&>]/g, "")}</text></svg>`
        res.setHeader("Content-Type", "image/svg+xml")
        res.setHeader("Cache-Control", "no-store")
        res.end(svg)
      })
    },
  }
}

/**
 * Writes `.br` and `.gz` copies of the built scripts, styles and SVGs next to them; the server
 * sends them to clients that accept the encoding (remi/server/spa.py), so nothing is compressed
 * per request.
 */
function precompress(): Plugin {
  const brotli = promisify(brotliCompress)
  const deflate = promisify(gzip)
  return {
    name: "remi-precompress",
    apply: "build",
    async writeBundle(options, bundle) {
      const dir = options.dir ?? "dist"
      const files = Object.keys(bundle).filter((name) => /\.(?:js|css|svg)$/.test(name))
      await Promise.all(
        files.map(async (name) => {
          const file = path.join(dir, name)
          const raw = await readFile(file)
          if (raw.length < 1024) return
          const [br, gz] = await Promise.all([
            brotli(raw, { params: { [zlib.BROTLI_PARAM_QUALITY]: 11, [zlib.BROTLI_PARAM_SIZE_HINT]: raw.length } }),
            deflate(raw, { level: 9 }),
          ])
          await Promise.all([writeFile(`${file}.br`, br), writeFile(`${file}.gz`, gz)])
        }),
      )
    },
  }
}

/**
 * THIRD-PARTY-NOTICES.txt next to index.html: minification drops the dependencies' license
 * comments, so the build lists every package it ships (bundled code, stylesheets a CSS file
 * imports, fonts, the vendored API viewers, every runtime dependency, the copied shadcn/ui
 * components, vite's and rolldown's helpers in the chunks) with its license text
 * (tools/notices.mjs). Settings → Licenses links to it.
 */
function thirdPartyNotices(): Plugin {
  return {
    name: "remi-third-party-notices",
    apply: "build",
    async generateBundle(_options, bundle) {
      const ids = new Set<string>()
      for (const output of Object.values(bundle)) {
        if (output.type === "chunk") for (const id of output.moduleIds) ids.add(id)
        else for (const name of output.originalFileNames) ids.add(path.resolve(import.meta.dirname, name))
      }
      // packages a stylesheet imports (Tailwind inlines them), the vendored API viewers (apiDocs())
      // and every runtime dependency (one that only re-exports another package has no module of its own)
      const modules = path.resolve(import.meta.dirname, "node_modules")
      const styles = path.resolve(import.meta.dirname, "src")
      const manifest = JSON.parse(await readFile(path.resolve(import.meta.dirname, "package.json"), "utf8")) as { dependencies?: Record<string, string> }
      const names = new Set(["swagger-ui-dist", "redoc", ...runtimeDependencies(manifest)])
      for (const file of await readdir(styles, { recursive: true })) {
        if (file.endsWith(".css")) for (const name of cssImportedPackages(await readFile(path.join(styles, file), "utf8"))) names.add(name)
      }
      for (const name of names) {
        const manifest = path.join(modules, name, "package.json")
        if (!existsSync(manifest)) this.error(`THIRD-PARTY-NOTICES.txt: ${name} is not installed`)
        ids.add(manifest)
      }
      const notices = await collectNotices(ids, { modules })
      if (notices.length === 0) this.error("no bundled package found for THIRD-PARTY-NOTICES.txt")
      const all = [...notices, ...(await vendoredNotices())].sort((a, b) => a.name.localeCompare(b.name))
      this.emitFile({ type: "asset", fileName: "THIRD-PARTY-NOTICES.txt", source: formatNotices(all) })
    },
  }
}

/**
 * The dev server (`pnpm dev`, `pnpm dev:mock`) answers THIRD-PARTY-NOTICES.txt itself, which only
 * the build writes (thirdPartyNotices()): the notices of the runtime dependencies, instead of a 404
 * behind Settings → Licenses.
 */
function devThirdPartyNotices(): Plugin {
  let text: Promise<string> | undefined
  return {
    name: "remi-dev-third-party-notices",
    apply: "serve",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (!/^\/THIRD-PARTY-NOTICES\.txt(?:\?|$)/.test(req.url ?? "")) return next()
        text ??= devNotices(import.meta.dirname)
        text.then(
          (body) => {
            res.setHeader("Content-Type", "text/plain; charset=utf-8")
            res.setHeader("Cache-Control", "no-store")
            res.end(body)
          },
          (error: unknown) => {
            text = undefined
            next(error)
          },
        )
      })
    },
  }
}

/**
 * The API documentation viewers the server shows at /docs (Swagger UI) and /redoc (ReDoc),
 * vendored into the build instead of loaded from a CDN: pinned versions (package.json), served by
 * the server itself under the page CSP, no third-party code on the app origin. Each package goes
 * to `assets/<package>-<version>/` (a new version is a new path, so the immutable caching of
 * /assets stays correct) with its license files; `api-docs.json` tells the server
 * (remi/server/api_docs.py) where they are.
 */
function apiDocs(): Plugin {
  const modules = path.resolve(import.meta.dirname, "node_modules")
  // `notices`: a bundle the package ships without the list of what it includes. ReDoc 3's keeps
  // its dependencies' license comments (ReDoc 2 listed them in redoc.standalone.js.LICENSE.txt,
  // as Swagger UI does), so the build writes that file from them.
  const packages: Record<string, { name: string; files: string[]; notices?: string }> = {
    swagger: { name: "swagger-ui-dist", files: ["swagger-ui-bundle.js", "swagger-ui.css", "swagger-ui-bundle.js.LICENSE.txt", "LICENSE", "NOTICE"] },
    redoc: { name: "redoc", files: ["bundles/redoc.standalone.js", "LICENSE"], notices: "bundles/redoc.standalone.js" },
  }
  // What ReDoc would load from or send to outside hosts on its own, replaced by something local:
  // - the two logos of its "API docs by Redocly" attribution (cdn.redoc.ly): the name as text, so
  //   the attribution and its link stay;
  // - its icon sets (cdn.redocly.com: a file-type icon on a code block's tab, a Font Awesome icon
  //   an API description names): an empty image each, the icon's path in the fragment. The labels
  //   beside them stay, and the server's API description shows neither;
  // - the collector of its usage telemetry, which the /redoc page turns off (`disable-telemetry`,
  //   remi/server/api_docs.py): no address left to send to.
  // A build whose viewer still names one of these hosts fails, so an upgrade cannot bring it back.
  // (a data URL that also fits an unquoted CSS url(): no space, quote or bracket)
  const svg = (body: string) => `data:image/svg+xml,${body.replace(/[ '<>#()]/g, (char) => `%${char.charCodeAt(0).toString(16).toUpperCase()}`)}`
  const wordmark = (text: string, width: number) =>
    svg(`<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 ${width} 14'><text y='11.5' textLength='${width}' lengthAdjust='spacingAndGlyphs' font-family='system-ui,sans-serif' font-size='13' font-weight='600' fill='#2467f2'>${text}</text></svg>`)
  const outside: [RegExp, string][] = [
    [/https:\/\/cdn\.redoc\.ly\/redoc\/logo-mini-full\.svg/g, wordmark("Redocly", 50)],
    [/https:\/\/cdn\.redoc\.ly\/redoc\/logo-mini\.svg/g, wordmark("R", 9)],
    [/https:\/\/cdn\.redocly\.com\/icons\/(?:fa|code)\/[\d.]+/g, `${svg("<svg xmlns='http://www.w3.org/2000/svg'/>")}#`],
    [/https:\/\/otel\.cloud\.redocly\.com\/v1\/traces/g, "about:blank"],
  ]
  // redocly.com itself is where ReDoc's links go (the attribution, the OpenAPI reference); its
  // subdomains are what the page would load from
  const forbidden = /https:\/\/(?:(?:[a-z0-9-]+\.)+redoc\.ly|(?:[a-z0-9-]+\.)+redocly\.com|cdn\.jsdelivr\.net|unpkg\.com|fonts\.(?:googleapis|gstatic)\.com)\//
  return {
    name: "remi-api-docs",
    apply: "build",
    async generateBundle() {
      const urls: Record<string, string> = {}
      for (const [key, { name, files, notices }] of Object.entries(packages)) {
        const root = path.join(modules, name)
        const { version } = JSON.parse(await readFile(path.join(root, "package.json"), "utf8")) as { version: string }
        for (const file of files) {
          const fileName = `assets/${name}-${version}/${path.basename(file)}`
          let source: string | Buffer = await readFile(path.join(root, file))
          if (/\.(?:js|css)$/.test(file)) {
            // the source maps are not shipped: no reference to a missing file
            source = source.toString("utf8").replace(/\n\/[/*]# sourceMappingURL=\S+?(?: ?\*\/)?\s*$/, "\n")
            for (const [pattern, local] of outside) source = source.replace(pattern, local)
            const remote = forbidden.exec(source)
            if (remote) this.error(`${name}/${file} loads ${remote[0]}…: add a local replacement in apiDocs()`)
            urls[`${key}${file.endsWith(".css") ? "Css" : "Js"}`] = fileName
            if (file === notices) {
              const comments = licenseComments(source)
              if (comments.length === 0) this.error(`${name}/${file} has no license comments left: list what it includes another way in apiDocs()`)
              this.emitFile({ type: "asset", fileName: `${fileName}.LICENSE.txt`, source: `${comments.join("\n\n")}\n` })
            }
          }
          this.emitFile({ type: "asset", fileName, source })
        }
      }
      this.emitFile({ type: "asset", fileName: "api-docs.json", source: `${JSON.stringify(urls, null, 2)}\n` })
    },
  }
}

/**
 * The license comments a minified bundle keeps (`/*! … *\/`, `/** @license … *\/`), each once, in
 * the bundle's order. One may sit in source the bundle holds as a string (a worker's), its line
 * ends written as `\r`.
 */
function licenseComments(source: string): string[] {
  const comments = source.match(/\/\*[*!]+(?=\s|\\r)[\s\S]*?\*\//g) ?? []
  return [...new Set(comments.filter((comment) => /licen[cs]e|copyright/i.test(comment)).map((comment) => comment.replace(/\\r(?=\n)|\r/g, "")))]
}

/**
 * Phosphor ships every icon in six weights. Almost every icon in the UI renders in `bold` only
 * (see `src/components/IconDefaults.tsx`); only the nav-rail and page icons (`src/app/routes.tsx`,
 * `src/app/icons.ts`, `src/app/NavRail.tsx`) ever switch to `regular`/`fill`. Drop unused weights
 * per icon def, and mark the pure re-export barrel `src/components/icons.tsx` side-effect-free so
 * lazy-only icons land in the lazy chunks that draw them instead of `shell`.
 */
const PHOSPHOR_BOLD_ONLY = new Set(["bold"])
const PHOSPHOR_NAV_WEIGHTS = new Set(["bold", "regular", "fill"])
const PHOSPHOR_NAV_DEFS = new Set([
  "BookOpen", "BracketsCurly", "CalendarDots", "Camera", "Cards", "ChartLine", "Cpu", "Cube",
  "Database", "DotsThree", "FileMagnifyingGlass", "Flask", "FrameCorners", "Gauge", "Gear",
  "GitMerge", "GridNine", "Image", "Images", "ListChecks", "ListNumbers", "MagicWand",
  "PaintBrush", "Palette", "PuzzlePiece", "Scroll", "SlidersHorizontal", "Stack", "Tag",
  "TerminalWindow", "Wrench",
])
function phosphorWeights(): Plugin {
  const entry = /\n {2}\[\n {4}"(\w+)",/g
  return {
    name: "remi-phosphor-weights",
    enforce: "pre",
    transform(code, id) {
      if (/[\\/]src[\\/]components[\\/]icons\.tsx$/.test(id)) return { code, map: null, moduleSideEffects: false }
      const defMatch = /@phosphor-icons[\\/]react[\\/]dist[\\/]defs[\\/]([^.\\/]+)\./.exec(id)
      if (!defMatch) return null
      const allowed = PHOSPHOR_NAV_DEFS.has(defMatch[1]!) ? PHOSPHOR_NAV_WEIGHTS : PHOSPHOR_BOLD_ONLY
      const starts = [...code.matchAll(entry)]
      const end = code.lastIndexOf("\n]);")
      if (starts.length === 0 || end < 0) return null
      const head = code.slice(0, starts[0]!.index)
      const kept = starts
        .map((match, i) => ({ weight: match[1]!, body: code.slice(match.index, i + 1 < starts.length ? starts[i + 1]!.index : end).replace(/,\s*$/, "") }))
        .filter((part) => allowed.has(part.weight))
        .map((part) => part.body)
      return { code: `${head}${kept.join(",")}${code.slice(end)}`, map: null }
    },
  }
}

/**
 * Writes dist/.remi-build-stamp, the hash of the sources launch.py compares
 * (tools/build-stamp.mjs): a build made on another machine and copied into webui/dist is
 * current, not rebuilt or reported out of date. Taken before the build reads the sources.
 */
function buildStamp(): Plugin {
  let stamp = ""
  return {
    name: "remi-build-stamp",
    apply: "build",
    buildStart() {
      stamp = sourceStamp(import.meta.dirname)
    },
    async writeBundle(options) {
      await writeFile(path.join(options.dir ?? "dist", STAMP_FILE), stamp)
    },
  }
}

export default defineConfig(({ mode }) => {
  const mock = loadEnv(mode, process.cwd(), "VITE_").VITE_MOCK === "1"
  return {
    plugins: [phosphorWeights(), react(), babel({ presets: [reactCompilerPreset()] }), tailwindcss(), mock && mockFiles(), devThirdPartyNotices(), apiDocs(), thirdPartyNotices(), precompress(), buildStamp()],
    resolve: { alias: { "@": path.resolve(import.meta.dirname, "./src") } },
    server: {
      proxy: mock
        ? undefined
        : {
            "/api": { target: backend, ws: true },
            "/sdapi": backend,
            // the server's ping (Reload UI / restart wait for it); the prefixes of remi/server/spa.py API_PREFIXES
            "/internal": backend,
          },
    },
    experimental: {
      // Chunks and preloads resolve relative to the importing module, so the app also
      // works under `--subpath`; index.html keeps absolute URLs (the server prefixes them).
      renderBuiltUrl: (_filename: string, { hostType }: { hostType: "js" | "css" | "html" }) =>
        hostType === "html" ? undefined : { relative: true },
    },
    build: {
      outDir: "dist",
      sourcemap: false,
      target: "es2023",
      chunkSizeWarningLimit: 600,
      rolldownOptions: {
        output: {
          codeSplitting: {
            // Everything the shell needs before first paint in three files (React, other libraries,
            // the app shell) instead of dozens of tiny shared chunks, none over the 150 KB gzip
            // chunk budget; lazily loaded code keeps rolldown's automatic splitting.
            groups: [
              { name: "react", tags: ["$initial"], test: /node_modules[\\/](?:\.pnpm[\\/])?(?:react|react-dom|scheduler)[@\\/]/, priority: 3 },
              { name: "vendor", tags: ["$initial"], test: /node_modules/, priority: 2 },
              { name: "shell", tags: ["$initial"], priority: 1 },
            ],
          },
        },
      },
    },
    test: {
      environment: "jsdom",
      setupFiles: ["./src/test/setup.ts"],
      // the measurement tools' own tests (tools/perf/*.test.mjs) run with the app's
      include: ["src/**/*.test.{ts,tsx}", "tools/**/*.test.mjs"],
      css: false,
      restoreMocks: true,
      // the persistent transform cache keys a module by its own text, so an `import.meta.glob`
      // scan (the locale coverage test) keeps the file list it saw first and passes stale
      fsModuleCache: false,
      // jsdom suites are CPU heavy: half the cores and generous timeouts keep runs stable under load
      // (the e2e server, pytest) instead of timing out; override with `--maxWorkers`.
      maxWorkers: "50%",
      testTimeout: 20_000,
      hookTimeout: 30_000,
      // `vitest run --coverage` (tools/check.sh): the floors sit a little under the measured
      // values (2026-10-20: lines 86.1%, statements 80.6%, functions 76.2%, branches 70.6%), so a
      // change that drops coverage noticeably fails the check. Raise them as coverage grows.
      coverage: {
        provider: "v8",
        include: ["src/**/*.{ts,tsx}"],
        exclude: ["src/**/*.test.{ts,tsx}", "src/test/**", "src/api/gen/**", "src/**/*.d.ts"],
        reporter: ["text-summary", ["text", { skipFull: true }]],
        reportsDirectory: "node_modules/.vitest-coverage",
        thresholds: { lines: 85, statements: 79.5, functions: 75, branches: 69.5 },
      },
    },
  }
})
