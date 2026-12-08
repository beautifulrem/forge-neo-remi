import { useRef } from "react"

/** Hidden `<input type="file">` paired with an `open()` callback; resets the input value after each pick. */
export function useFilePicker(
  onPick: (file: File) => void,
  options: { accept?: string; testId?: string; id?: string; multiple?: boolean; onPickMany?: (files: File[]) => void } = {},
) {
  const ref = useRef<HTMLInputElement>(null)
  const open = () => ref.current?.click()
  const input = (
    <input
      ref={ref}
      id={options.id}
      type="file"
      accept={options.accept}
      multiple={options.multiple}
      hidden
      data-testid={options.testId}
      onChange={(event) => {
        const files = Array.from(event.target.files ?? [])
        event.target.value = ""
        if (files.length === 0) return
        if (options.onPickMany) options.onPickMany(files)
        else onPick(files[0]!)
      }}
    />
  )
  return { open, input }
}
