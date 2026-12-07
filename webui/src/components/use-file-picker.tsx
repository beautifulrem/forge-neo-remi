import { useRef } from "react"

/** Hidden `<input type="file">` paired with an `open()` callback; resets the input value after each pick. */
export function useFilePicker(
  onPick: (file: File) => void,
  options: { accept?: string; testId?: string; id?: string } = {},
) {
  const ref = useRef<HTMLInputElement>(null)
  const open = () => ref.current?.click()
  const input = (
    <input
      ref={ref}
      id={options.id}
      type="file"
      accept={options.accept}
      hidden
      data-testid={options.testId}
      onChange={(event) => {
        const file = event.target.files?.[0]
        event.target.value = ""
        if (file) onPick(file)
      }}
    />
  )
  return { open, input }
}
