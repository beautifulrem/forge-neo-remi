/**
 * The SPA's sign-in form (`--auth`): the server renders no login page, so
 * the app shows it while signed out, and over the app when a request is
 * refused with 401 (the app keeps its state).
 */
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { api } from "@/api/endpoints"
import { useSession } from "@/api/session"
import { IconDefaults } from "@/components/IconDefaults"
import { recordFetch } from "@/test/fetch-recorder"
import { AuthGate } from "./AuthGate"
// Load the real form before the DOM assertions start their one-second wait.
import "./SignIn"

afterEach(() => {
  useSession.setState({ state: "signed-in", user: null, source: null })
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

function fill(user: string, password: string) {
  fireEvent.change(screen.getByLabelText("Username"), { target: { value: user } })
  fireEvent.change(screen.getByLabelText("Password"), { target: { value: password } })
  fireEvent.click(screen.getByRole("button", { name: "Sign in" }))
}

describe("sign-in", () => {
  it("signed out: only the form renders, and a wrong password says so", async () => {
    useSession.setState({ state: "signed-out" })
    recordFetch((request) => (request.path === "/api/v2/auth/login" ? { status: 401, body: { detail: "wrong username or password" } } : undefined))
    render(
      <IconDefaults>
        <AuthGate>
          <p>the app</p>
        </AuthGate>
      </IconDefaults>,
    )
    expect(screen.queryByText("the app")).toBeNull()
    expect(await screen.findByRole("heading", { name: "Sign in to Remi WebUI" })).toBeInTheDocument()
    const button = screen.getByRole("button", { name: "Sign in" })
    expect(button.querySelector("svg path, svg line, svg polyline, svg circle")).not.toBeNull()
    fill("ann", "nope")
    // the alert is a live region there from the start: wait for its text, not for it
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Wrong username or password."))
    expect(screen.getByLabelText("Password")).toHaveValue("")
  })

  it("says to wait when the server throttles the attempts", async () => {
    useSession.setState({ state: "signed-out" })
    recordFetch(() => ({ status: 429, body: { detail: "too many failed logins; wait a minute" } }))
    render(<AuthGate>{null}</AuthGate>)
    await screen.findByLabelText("Username")
    fill("ann", "x")
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Too many attempts, wait a minute."))
  })

  it("signing in reloads the page that was asked for", async () => {
    useSession.setState({ state: "signed-out" })
    const reload = vi.fn()
    vi.stubGlobal("location", { ...window.location, reload, origin: window.location.origin, href: window.location.href })
    const { requests } = recordFetch()
    render(<AuthGate>{null}</AuthGate>)
    await screen.findByLabelText("Username")
    fill("ann", "s3cret")
    await waitFor(() => expect(reload).toHaveBeenCalled())
    expect(requests.at(-1)).toMatchObject({ method: "POST", path: "/api/v2/auth/login", body: { username: "ann", password: "s3cret" } })
  })

  it("a 401 while the app is open shows the form over it; signing in keeps the app", async () => {
    useSession.setState({ state: "signed-in", user: "ann" })
    let signedIn = false
    recordFetch((request) => (request.path === "/api/v2/auth/login" ? ((signedIn = true), undefined) : signedIn ? undefined : { status: 401, body: { detail: "Not authenticated" } }))
    render(
      <AuthGate>
        <p>the app</p>
      </AuthGate>,
    )
    await act(async () => {
      await api.queue.status().catch(() => {})
    })
    const dialog = await screen.findByRole("dialog", { name: "Sign in" })
    expect(dialog).toHaveTextContent("Your session has ended.")
    expect(screen.getByText("the app")).toBeInTheDocument() // still mounted, inert behind the form
    expect(screen.getByText("the app").closest("[inert]")).not.toBeNull()
    expect(screen.getByLabelText("Username")).toHaveValue("ann")
    fill("ann", "s3cret")
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
    expect(useSession.getState()).toMatchObject({ state: "signed-in", user: "ann" })
    expect(screen.getByText("the app").closest("[inert]")).toBeNull()
  })

  // GNU AGPL v3 section 13: whoever reaches the server is offered its source, signed in or not
  it("links the source code under the sign-in form", async () => {
    useSession.setState({ state: "signed-out", source: "https://example.org/remi/tree/remi" })
    render(<AuthGate>{null}</AuthGate>)
    const link = await screen.findByRole("link", { name: "Source code" })
    expect(link).toHaveAttribute("href", "https://example.org/remi/tree/remi")
    expect(link).toHaveAttribute("rel", "noreferrer noopener")
    // after the Sign in button in the tab order, its 40 px target clear of the button
    expect(screen.getByRole("button", { name: "Sign in" }).compareDocumentPosition(link) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    expect(link).toHaveClass("relative", "after:absolute", "after:-inset-y-3")
  })

  it("links the source code in the form over the app as well", async () => {
    useSession.setState({ state: "expired", user: "ann", source: "https://example.org/remi/tree/0123abc" })
    render(
      <AuthGate>
        <p>the app</p>
      </AuthGate>,
    )
    const dialog = await screen.findByRole("dialog", { name: "Sign in" })
    expect(within(dialog).getByRole("link", { name: "Source code" })).toHaveAttribute("href", "https://example.org/remi/tree/0123abc")
  })

  it("a refused sign-in request is not a lost session", async () => {
    recordFetch(() => ({ status: 401, body: { detail: "wrong username or password" } }))
    await api.auth.login("ann", "x").catch(() => {})
    expect(useSession.getState().state).toBe("signed-in")
  })
})
