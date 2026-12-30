import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { DeleteDialog } from "./DeleteDialog"

function renderDialog(ids: string[]) {
  const onConfirm = vi.fn()
  render(<DeleteDialog ids={ids} onCancel={() => {}} onConfirm={onConfirm} />)
  return { dialog: screen.getByRole("alertdialog"), onConfirm }
}

describe("DeleteDialog", () => {
  it("opens with the focus on Cancel, not on deleting the files", async () => {
    render(<DeleteDialog ids={["file-1", "file-2"]} onCancel={vi.fn()} onConfirm={vi.fn()} />)
    const cancel = await screen.findByRole("button", { name: "Cancel" })
    await waitFor(() => expect(document.activeElement).toBe(cancel))
    expect(screen.getByRole("checkbox", { name: "Also delete the files from disk" })).not.toHaveFocus()
  })

  // Removing one image said "The images leave the gallery; their files stay…".
  it("speaks of one image in the singular", () => {
    const { dialog } = renderDialog(["a"])
    expect(within(dialog).getByText("Remove this image?")).toBeInTheDocument()
    expect(within(dialog).getByText("The image leaves the gallery; its file stays in the output folder.")).toBeInTheDocument()
    fireEvent.click(within(dialog).getByRole("checkbox"))
    expect(within(dialog).getByText("The file is deleted from the output folder. This cannot be undone.")).toBeInTheDocument()
    expect(within(dialog).getByText("Also delete the file from disk")).toBeInTheDocument()
    expect(within(dialog).getByRole("button", { name: "Delete file" })).toBeInTheDocument()
  })

  it("speaks of several images in the plural", () => {
    const { dialog, onConfirm } = renderDialog(["a", "b"])
    expect(within(dialog).getByText("Remove 2 images?")).toBeInTheDocument()
    expect(within(dialog).getByText("The images leave the gallery; their files stay in the output folder.")).toBeInTheDocument()
    fireEvent.click(within(dialog).getByRole("checkbox"))
    expect(within(dialog).getByText("The files are deleted from the output folder. This cannot be undone.")).toBeInTheDocument()
    expect(within(dialog).getByText("Also delete the files from disk")).toBeInTheDocument()
    fireEvent.click(within(dialog).getByRole("button", { name: "Delete files" }))
    expect(onConfirm).toHaveBeenCalledWith(["a", "b"], true)
  })

  it("resets the disk deletion option when closed and reopened with new ids", () => {
    const onConfirm = vi.fn()
    const { rerender } = render(<DeleteDialog ids={["a"]} onCancel={vi.fn()} onConfirm={onConfirm} />)
    const dialog = screen.getByRole("alertdialog")
    const checkbox = within(dialog).getByRole("checkbox")
    fireEvent.click(checkbox)
    expect(checkbox).toHaveAttribute("aria-checked", "true")
    expect(within(dialog).getByRole("button", { name: "Delete file" })).toBeInTheDocument()

    rerender(<DeleteDialog ids={null} onCancel={vi.fn()} onConfirm={onConfirm} />)
    rerender(<DeleteDialog ids={["b"]} onCancel={vi.fn()} onConfirm={onConfirm} />)

    const reopened = screen.getByRole("alertdialog")
    expect(within(reopened).getByRole("checkbox")).toHaveAttribute("aria-checked", "false")
    expect(within(reopened).getByRole("button", { name: "Remove" })).toBeInTheDocument()
  })

  it("blocks cancel and disables controls while pending", () => {
    const onCancel = vi.fn()
    const onConfirm = vi.fn()
    render(<DeleteDialog ids={["a"]} pending onCancel={onCancel} onConfirm={onConfirm} />)
    const dialog = screen.getByRole("alertdialog")
    expect(within(dialog).getByRole("button", { name: "Remove" })).toBeDisabled()
    expect(within(dialog).getByRole("checkbox")).toHaveAttribute("aria-disabled", "true")
    fireEvent.click(within(dialog).getByRole("button", { name: "Cancel" }))
    fireEvent.keyDown(dialog, { key: "Escape" })
    expect(onCancel).not.toHaveBeenCalled()
    expect(onConfirm).not.toHaveBeenCalled()
  })
})
