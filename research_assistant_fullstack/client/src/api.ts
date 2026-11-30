export type Source = { source: string; chunks: number }
export type Turn = { question: string; answer: string; sources?: string[] }

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch("/api" + url, init)
  if (!res.ok) {
    const body = await res.json().catch(() => ({}))
    throw new Error(typeof body.detail === "string" ? body.detail : "Request failed (" + res.status + ")")
  }
  return res.json()
}

export function post(value: unknown): RequestInit {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) }
}

type EventData = { text?: string; sources?: string[] }

export async function streamAnswer(
  question: string, session_id: string, advanced: boolean,
  receive: (event: string, data: EventData) => void,
) {
  const res = await fetch("/api/research/stream", post({ question, session_id, advanced }))
  if (!res.ok || !res.body) throw new Error("Unable to open answer stream (" + res.status + ")")
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader()
  let pending = ""
  try {
    while (true) {
      const { done, value } = await reader.read()
      if (done) throw new Error("Connection closed before the answer finished.")
      pending += value
      let boundary: number
      while ((boundary = pending.indexOf("\n\n")) >= 0) {
        const lines = pending.slice(0, boundary).split("\n")
        pending = pending.slice(boundary + 2)
        const event = lines.find(line => line.startsWith("event: "))?.slice(7)
        const raw = lines.find(line => line.startsWith("data: "))?.slice(6)
        if (!event || !raw) continue
        const data: EventData = JSON.parse(raw)
        if (event === "error") throw new Error(data.text)
        if (event === "done") return
        receive(event, data)
      }
    }
  } finally {
    await reader.cancel()
    reader.releaseLock()
  }
}
