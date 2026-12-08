/** Icon button that copies text to the clipboard and briefly flashes a checkmark, cleaning its timer on unmount. */
import { Check, Copy } from "@/components/icons"
import { useEffect, useRef, useState } from "react"
import { Button } from "@/components/ui/button"
import { copyText } from "@/features/gallery/files"

export function CopyButton({ text, label, title, className }: { text: string; label: string; title?: string; className?: string }) {
  const [copied, setCopied] = useState(false)
  const timer = useRef<ReturnType<typeof setTimeout>>(undefined)
  useEffect(() => () => clearTimeout(timer.current), [])
  return (
    <Button
      variant="ghost"
      size="icon-xs"
      aria-label={label}
      title={title}
      className={className}
      onClick={() =>
        void copyText(text).then((ok) => {
          if (!ok) return
          setCopied(true)
          clearTimeout(timer.current)
          timer.current = setTimeout(() => setCopied(false), 1200)
        })
      }
    >
      {copied ? <Check className="text-success" /> : <Copy />}
    </Button>
  )
}
