/** Shared loading dialog shell for network metadata viewer and sidecar editor. */
import { useQuery } from "@tanstack/react-query"
import type { ReactNode } from "react"
import type { NetworkItem, NetworkMeta } from "@/api/types"
import { QueryState } from "@/components/LoadFailed"
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog"
import { metaQuery } from "./queries"

export function MetaDialogShell({
  item,
  open,
  onOpenChange,
  title,
  description,
  sizeClass,
  skeleton,
  children,
}: {
  item: NetworkItem | null
  open: boolean
  onOpenChange: (open: boolean) => void
  title: string
  description: string | undefined
  sizeClass: string
  skeleton: ReactNode
  children: (meta: NetworkMeta) => ReactNode
}) {
  const meta = useQuery({ ...metaQuery(item?.kind ?? "", item?.name ?? ""), enabled: Boolean(item && open) })
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className={`flex flex-col gap-4 ${sizeClass}`}>
        <DialogHeader className="pr-8">
          <DialogTitle className="truncate" title={item?.title}>{title}</DialogTitle>
          <DialogDescription>{description}</DialogDescription>
        </DialogHeader>
        <QueryState query={meta} loading={skeleton}>
          {() => (meta.data ? children(meta.data) : skeleton)}
        </QueryState>
      </DialogContent>
    </Dialog>
  )
}
