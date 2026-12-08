import { FileUp, Loader2 } from "@/components/icons"
import type { FileNode } from "../schema"
import { useUploadInfo } from "../uploads"
import { SingleUploadField, useSingleUpload } from "./SingleUploadField"

const firstFile = (files: File[]) => files.slice(0, 1)

/** One uploaded file (`accept` filters the browser's picker); the drop zone is named by the field label. */
export function FileInput({ node }: { node: FileNode }) {
  const upload = useSingleUpload(node, firstFile)
  const { field: { label, t }, value, busy, hintId } = upload
  const uploaded = useUploadInfo(value)
  return (
    <SingleUploadField
      upload={upload}
      accept={node.accept ?? undefined}
      ariaLabel={value ? t("Replace file") : t("Choose a file")}
      removeLabel={label ? t("Remove {{label}}", { label }) : t("Remove file")}
      wrapperClassName="flex items-center gap-1.5"
      dropZoneClassName="flex h-8 min-w-0 flex-1 items-center gap-2 px-2.5 text-sm"
    >
      {busy ? <Loader2 className="size-4 shrink-0 animate-spin" aria-hidden /> : <FileUp className="size-4 shrink-0 text-muted-foreground" aria-hidden />}
      <span id={hintId} className={value ? "truncate" : "truncate text-muted-foreground"} title={value ? (uploaded?.name ?? value) : undefined}>
        {value ? (uploaded?.name ?? value) : node.accept ? t("Choose a file ({{types}})", { types: node.accept }) : t("Choose a file")}
      </span>
    </SingleUploadField>
  )
}
