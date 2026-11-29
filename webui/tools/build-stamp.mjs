/**
 * The build stamp (dist/.remi-build-stamp): a hash of what the build reads, the one
 * `webui_source_stamp` in modules/launch_utils.py computes. launch.py rebuilds the app when
 * the stamp of webui/dist differs from its sources; `pnpm build` writes it (vite.config.ts),
 * so a build made on another machine and copied over counts as current.
 *
 * Files are hashed in the order of their POSIX paths (UTF-8, as Python sorts them), with CRLF
 * read as LF: a Windows checkout of the same sources has the same stamp.
 *
 * `node tools/build-stamp.mjs [webui folder]` prints the stamp.
 */
import { createHash } from "node:crypto"
import { readdirSync, readFileSync, statSync } from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

/** WEBUI_SOURCES of modules/launch_utils.py (a test keeps the two equal). */
export const WEBUI_SOURCES = [
  "package.json",
  "pnpm-lock.yaml",
  "pnpm-workspace.yaml",
  "index.html",
  "vite.config.ts",
  "tsconfig.json",
  "tsconfig.app.json",
  "tsconfig.node.json",
  "src",
  "public",
  "tools/pnpmfile.cjs",
  "tools/notices.mjs",
  "tools/build-stamp.mjs",
  "tools/shadcn-ui.LICENSE.txt",
  "tools/react-remove-scroll-bar.LICENSE.txt",
]

export const STAMP_FILE = ".remi-build-stamp"

/** The files under `dir`, as Python's `Path.rglob("*")` + `is_file()` finds them: linked folders are not entered, links to files count. */
function filesUnder(dir, found = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const file = path.join(dir, entry.name)
    if (entry.isDirectory()) filesUnder(file, found)
    else if (entry.isFile()) found.push(file)
    else if (entry.isSymbolicLink()) {
      try {
        if (statSync(file).isFile()) found.push(file)
      } catch {
        // a broken link is no file
      }
    }
  }
  return found
}

/** `bytes.replace(b"\r\n", b"\n")` */
function lf(bytes) {
  if (!bytes.includes(13)) return bytes
  const out = Buffer.allocUnsafe(bytes.length)
  let length = 0
  for (let i = 0; i < bytes.length; i++) {
    if (bytes[i] === 13 && bytes[i + 1] === 10) continue
    out[length++] = bytes[i]
  }
  return out.subarray(0, length)
}

function statOrNull(file) {
  try {
    return statSync(file)
  } catch {
    return null
  }
}

/** The stamp of the sources in `webuiDir`. */
export function sourceStamp(webuiDir) {
  const digest = createHash("sha256")
  for (const name of WEBUI_SOURCES) {
    const root = path.join(webuiDir, name)
    const stat = statOrNull(root)
    const files = stat?.isDirectory() ? filesUnder(root) : stat?.isFile() ? [root] : []
    const relative = files.map((file) => path.relative(webuiDir, file).split(path.sep).join("/"))
    relative.sort((a, b) => Buffer.compare(Buffer.from(a, "utf8"), Buffer.from(b, "utf8")))
    for (const file of relative) {
      digest.update(Buffer.from(`${file}\0`, "utf8"))
      digest.update(createHash("sha256").update(lf(readFileSync(path.join(webuiDir, file)))).digest())
    }
  }
  return digest.digest("hex")
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  console.log(sourceStamp(path.resolve(process.argv[2] ?? path.join(import.meta.dirname, ".."))))
}
