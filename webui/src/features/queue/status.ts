/** The queue state shared by the Queue page and the navigation's queued-count badge. */
import { useQuery } from "@tanstack/react-query"
import { queueStatusQuery } from "@/api/queries"
import type { QueueStatus } from "@/api/types"

export function useQueueStatus(enabled = true): QueueStatus | undefined {
  const status = useQuery({ ...queueStatusQuery, enabled })
  // A disabled query still returns what another observer cached (e.g. the Queue item's count).
  return enabled ? status.data : undefined
}

/** Jobs waiting in the queue (0 while `enabled` is false). */
export function useQueuedCount(enabled = true): number {
  return useQueueStatus(enabled)?.size ?? 0
}
