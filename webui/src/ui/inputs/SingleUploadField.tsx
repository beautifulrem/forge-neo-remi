/** Shared single-file/image upload state and DropZone + remove-button chrome (`FileInput` and `UploadImageInput`). */
// oxlint-disable react/only-export-components -- shared upload hook and field component
import type { ReactNode } from "react"
import { X } from "@/components/icons"
import { Button } from "@/components/ui/button"
import { labelId } from "../a11y"
import { ParamField } from "../Field"
import { useFieldParam, useForm } from "../hooks"
import { pendingWrite } from "../pending-writes"
import type { FileNode, ImageNode } from "../schema"
import { releaseUpload, useUploader } from "../uploads"
import { DropZone } from "./DropZone"

export function useSingleUpload(node: FileNode | ImageNode, selectFiles: (files: File[]) => File[]) {
  const field = useFieldParam<string | null>(node)
  const { upload, busy } = useUploader()
  const { formId, store } = useForm()
  const value = typeof field.param.value === "string" ? field.param.value : null

  // a submit pressed while it uploads waits for the file
  const onFiles = (files: File[]) =>
    pendingWrite(formId, async () => {
      const [first] = await upload(selectFiles(files))
      if (!first) return
      const prev = store.getState().values[field.param.owner]?.[node.name]
      field.param.setValue(first.id)
      if (typeof prev === "string" && prev !== first.id) releaseUpload(prev)
    })

  const remove = () => {
    if (!value) return
    field.param.setValue(null)
    releaseUpload(value)
  }

  return { field, value, busy, onFiles, remove, hintId: `${field.id}-hint` }
}

export function SingleUploadField({
  upload,
  accept,
  ariaLabel,
  removeLabel,
  wrapperClassName,
  dropZoneClassName,
  removeVariant = "ghost",
  removeSize = "icon",
  removeClassName,
  children,
}: {
  upload: ReturnType<typeof useSingleUpload>
  accept?: string
  ariaLabel: string
  removeLabel: string
  wrapperClassName: string
  dropZoneClassName?: string
  removeVariant?: "ghost" | "secondary"
  removeSize?: "icon" | "icon-sm"
  removeClassName?: string
  children: ReactNode
}) {
  const { field, value, onFiles, remove } = upload
  const { id, param, label, disabled } = field
  return (
    <ParamField field={field} labelFor={false}>
      <div className={wrapperClassName}>
        <DropZone
          id={id}
          onFiles={onFiles}
          accept={accept}
          disabled={disabled}
          aria-labelledby={label ? labelId(id) : undefined}
          aria-label={label ? undefined : ariaLabel}
          aria-describedby={field.describedBy}
          aria-invalid={Boolean(param.error)}
          className={dropZoneClassName}
        >
          {children}
        </DropZone>
        {value ? (
          <Button
            variant={removeVariant}
            size={removeSize}
            aria-label={removeLabel}
            onClick={remove}
            disabled={disabled}
            className={removeClassName}
          >
            <X />
          </Button>
        ) : null}
      </div>
    </ParamField>
  )
}
