/** Global Phosphor icon defaults (`bold`: regular is too faint at 14–16 px). */
import { IconContext } from "@phosphor-icons/react/dist/lib/context"
import type { IconProps } from "@phosphor-icons/react/dist/lib/types"
import type { ReactNode } from "react"

const DEFAULTS: IconProps = { weight: "bold", size: 24 }

export function IconDefaults({ children }: { children: ReactNode }) {
  return <IconContext value={DEFAULTS}>{children}</IconContext>
}
