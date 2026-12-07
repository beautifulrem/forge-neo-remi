/** Linear A1111 prompt tokenizer for syntax highlighting and bracket diagnostics. */

export type PromptTokenKind = "bracket" | "bracket-error" | "weight" | "schedule" | "extra" | "extra-weight" | "keyword" | "wildcard" | "comment" | "escape"
export type PromptToken = { from: number; to: number; kind: PromptTokenKind; depth?: number }
export type BracketProblem = { from: number; to: number; char: string; kind: "unclosed" | "unmatched" }

const OPEN: Record<string, string> = { "(": ")", "[": "]", "{": "}" }
const CLOSE: Record<string, string> = { ")": "(", "]": "[", "}": "{" }
const EXTRA = /<(\w+):([^<>\n]*)>/y
const NUMBER = /^\s*-?(?:\d+\.?\d*|\.\d+)\s*$/
const ATTENTION_WEIGHT = /:\s*-?(?:\d+\.?\d*|\.\d+)\s*(?=\))/y
const SCHEDULE_STEP = /\s*-?(?:\d+\.?\d*|\.\d+)\s*(?=\])/y
const WILDCARD = /__[\w\-/.*]+__/y
const KEYWORD = /(?:BREAK|AND)(?![\w])/y
const isWord = (c: string | undefined) => c !== undefined && /\w/.test(c)
const matchAt = (re: RegExp, text: string, at: number) => ((re.lastIndex = at), re.exec(text))

export function tokenizePrompt(text: string): PromptToken[] {
  const tokens: PromptToken[] = []
  const stack: { char: string; token: PromptToken }[] = []
  for (let i = 0; i < text.length; ) {
    const c = text[i]!
    if ((i === 0 || text[i - 1] === "\n") && c === "#") {
      const end = text.indexOf("\n", i)
      const to = end < 0 ? text.length : end
      tokens.push({ from: i, to, kind: "comment" })
      i = to
      continue
    }
    if (c === "\\" && i + 1 < text.length) { tokens.push({ from: i, to: i + 2, kind: "escape" }); i += 2; continue }
    if (c === "<") {
      const m = matchAt(EXTRA, text, i)
      if (m) {
        tokens.push({ from: i, to: i + m[0].length, kind: "extra" })
        let at = i + m[1]!.length + 2
        m[2]!.split(":").forEach((part, idx) => {
          if (idx > 0 && NUMBER.test(part)) tokens.push({ from: at, to: at + part.length, kind: "extra-weight" })
          at += part.length + 1
        })
        i += m[0].length
        continue
      }
    }
    if (c in OPEN) {
      const token: PromptToken = { from: i, to: i + 1, kind: "bracket", depth: stack.length }
      tokens.push(token)
      stack.push({ char: c, token })
      i++
      continue
    }
    if (c in CLOSE) {
      const top = stack.at(-1)
      if (top && top.char === CLOSE[c]) { stack.pop(); tokens.push({ from: i, to: i + 1, kind: "bracket", depth: stack.length }) }
      else tokens.push({ from: i, to: i + 1, kind: "bracket-error" })
      i++
      continue
    }
    const inside = stack.at(-1)?.char
    if (c === ":" && inside === "(") {
      const m = matchAt(ATTENTION_WEIGHT, text, i)
      if (m) { tokens.push({ from: i, to: i + m[0].length, kind: "weight" }); i += m[0].length; continue }
    }
    if (c === ":" && inside === "[") {
      tokens.push({ from: i, to: i + 1, kind: "schedule" })
      const m = matchAt(SCHEDULE_STEP, text, i + 1)
      if (m) tokens.push({ from: i + 1, to: i + 1 + m[0].length, kind: "weight" })
      i += 1 + (m?.[0].length ?? 0)
      continue
    }
    if (c === "|" && (inside === "[" || inside === "{")) { tokens.push({ from: i, to: i + 1, kind: "schedule" }); i++; continue }
    if ((c === "B" || c === "A") && !isWord(text[i - 1])) {
      const m = matchAt(KEYWORD, text, i)
      if (m) { tokens.push({ from: i, to: i + m[0].length, kind: "keyword" }); i += m[0].length; continue }
    }
    if (c === "_" && text[i + 1] === "_" && !isWord(text[i - 1])) {
      const m = matchAt(WILDCARD, text, i)
      if (m) { tokens.push({ from: i, to: i + m[0].length, kind: "wildcard" }); i += m[0].length; continue }
    }
    i++
  }
  for (const open of stack) open.token.kind = "bracket-error"
  return tokens
}

export function bracketProblems(text: string, tokens: readonly PromptToken[] = tokenizePrompt(text)): BracketProblem[] {
  return tokens
    .filter((tk) => tk.kind === "bracket-error")
    .map((tk) => {
      const char = text.slice(tk.from, tk.to)
      return { from: tk.from, to: tk.to, char, kind: char in OPEN ? "unclosed" : "unmatched" }
    })
}
