/** Zero-dependency word/token LCS diff for before/after prompt comparison. */

export type DiffSegment = { kind: "equal" | "add" | "del"; text: string }

const tokenize = (text: string) => (text ? (text.match(/\s+|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]/g) ?? [text]) : [])

function mergeSegments(segments: DiffSegment[]): DiffSegment[] {
  const out: DiffSegment[] = []
  for (const seg of segments) {
    if (!seg.text) continue
    const last = out.at(-1)
    if (last && last.kind === seg.kind) last.text += seg.text
    else out.push({ ...seg })
  }
  return out
}

export function diffPromptTokens(before: string, after: string): DiffSegment[] {
  if (before === after) return before ? [{ kind: "equal", text: before }] : []
  if (!before) return [{ kind: "add", text: after }]
  if (!after) return [{ kind: "del", text: before }]
  const a = tokenize(before)
  const b = tokenize(after)
  let start = 0
  while (start < a.length && start < b.length && a[start] === b[start]) start++
  let endA = a.length
  let endB = b.length
  while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) { endA--; endB-- }

  const prefix: DiffSegment[] = start ? [{ kind: "equal", text: a.slice(0, start).join("") }] : []
  const suffix: DiffSegment[] = endA < a.length ? [{ kind: "equal", text: a.slice(endA).join("") }] : []
  const midA = a.slice(start, endA)
  const midB = b.slice(start, endB)
  if (!midA.length) return mergeSegments([...prefix, { kind: "add", text: midB.join("") }, ...suffix])
  if (!midB.length) return mergeSegments([...prefix, { kind: "del", text: midA.join("") }, ...suffix])
  if (midA.length * midB.length > 250_000) return mergeSegments([...prefix, { kind: "del", text: midA.join("") }, { kind: "add", text: midB.join("") }, ...suffix])

  const n = midA.length
  const m = midB.length
  const stride = m + 1
  const dp = new Uint16Array((n + 1) * stride)
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i * stride + j] = midA[i] === midB[j] ? (dp[(i + 1) * stride + j + 1] ?? 0) + 1 : Math.max(dp[(i + 1) * stride + j] ?? 0, dp[i * stride + j + 1] ?? 0)
    }
  }
  const mid: DiffSegment[] = []
  let i = 0
  let j = 0
  while (i < n && j < m) {
    if (midA[i] === midB[j]) { mid.push({ kind: "equal", text: midA[i]! }); i++; j++ }
    else if ((dp[(i + 1) * stride + j] ?? 0) >= (dp[i * stride + j + 1] ?? 0)) mid.push({ kind: "del", text: midA[i++]! })
    else mid.push({ kind: "add", text: midB[j++]! })
  }
  while (i < n) mid.push({ kind: "del", text: midA[i++]! })
  while (j < m) mid.push({ kind: "add", text: midB[j++]! })
  return mergeSegments([...prefix, ...mid, ...suffix])
}
