/** Renders the app when signed in (or no login is needed), lazy-loading SignIn only when `--auth` requires it. */
import { type ReactNode, Suspense } from "react"
import { useSession } from "@/api/session"
import { retryableLazy } from "@/lib/retryable-lazy"

const SignInScreen = retryableLazy(() => import("./SignIn").then((m) => ({ default: m.SignInScreen })))
const SignInDialog = retryableLazy(() => import("./SignIn").then((m) => ({ default: m.SignInDialog })))

export function AuthGate({ children }: { children: ReactNode }) {
  const state = useSession((s) => s.state)
  if (state === "signed-out") {
    return (
      <Suspense fallback={null}>
        <SignInScreen />
      </Suspense>
    )
  }
  return (
    <>
      {/* inert: nothing behind the form takes focus or clicks while it is open */}
      <div className="contents" inert={state === "expired"}>
        {children}
      </div>
      {state === "expired" ? (
        <Suspense fallback={null}>
          <SignInDialog />
        </Suspense>
      ) : null}
    </>
  )
}
