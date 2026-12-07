/** Mock login (`--auth`), gated on `sessionStorage["remi-mock-login"]`. */
import { MOCK_SOURCE_URL } from "./fixtures"
import { MockHttpError, type MockRoute, route } from "./router"

const REQUIRED = "remi-mock-login"
const SESSION = "remi-mock-session"
export const MOCK_USER = "demo"
export const MOCK_PASSWORD = "demo"

const storage = () => (typeof sessionStorage === "undefined" ? null : sessionStorage)
const required = () => storage()?.getItem(REQUIRED) != null
const user = () => (required() ? (storage()?.getItem(SESSION) ?? null) : null)

export function mockRefusal(path: string): MockHttpError | null {
  if (!required() || user() !== null || path.startsWith("/auth/")) return null
  return new MockHttpError(401, { detail: "Not authenticated" })
}

export const authRoutes: MockRoute[] = [
  route("GET", "/auth/status", () => ({ required: required(), user: user(), source_url: MOCK_SOURCE_URL })),
  route("POST", "/auth/login", ({ body }) => {
    const { username, password } = (body ?? {}) as { username?: string; password?: string }
    if (!required()) return undefined
    if (username !== MOCK_USER || password !== MOCK_PASSWORD) throw new MockHttpError(401, { detail: "wrong username or password" })
    storage()?.setItem(SESSION, username)
    return undefined
  }),
  route("POST", "/auth/logout", () => (storage()?.removeItem(SESSION), undefined)),
]
