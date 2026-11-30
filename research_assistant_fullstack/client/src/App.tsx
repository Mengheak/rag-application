import { useEffect, useRef, useState, type FormEvent } from "react"
import { request, streamAnswer, type Source, type Turn } from "./api"
import Library from "./Library"

function initialSession() {
  const id = localStorage.getItem("policylens.session") || crypto.randomUUID()
  localStorage.setItem("policylens.session", id)
  return id
}

export default function App() {
  const [session, setSession] = useState(initialSession)
  const [sources, setSources] = useState<Source[]>([])
  const [turns, setTurns] = useState<Turn[]>([])
  const [question, setQuestion] = useState("")
  const [advanced, setAdvanced] = useState(false)
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(true)
  const [status, setStatus] = useState("")
  const [error, setError] = useState("")
  const bottom = useRef<HTMLDivElement>(null)
  async function reload() { setSources(await request<Source[]>("/documents")) }
  useEffect(() => {
    let active = true
    setLoading(true)
    Promise.all([request<Source[]>("/documents"), request<Turn[]>("/sessions/" + session)])
      .then(([docs, history]) => { if (active) { setSources(docs); setTurns(history) } })
      .catch(err => { if (active) setError(String(err)) })
      .finally(() => { if (active) setLoading(false) })
    return () => { active = false }
  }, [session])
  useEffect(() => { bottom.current?.scrollIntoView({ block: "nearest" }) }, [turns])

  function updateLast(change: (turn: Turn) => Turn) {
    setTurns(list => [...list.slice(0, -1), change(list[list.length - 1])])
  }
  async function send(e: FormEvent) {
    e.preventDefault()
    if (busy || !question.trim()) return
    const query = question.trim()
    setQuestion(""); setError(""); setBusy(true); setStatus("Searching documents…")
    setTurns(list => [...list, { question: query, answer: "" }])
    try {
      await streamAnswer(query, session, advanced, (event, data) => {
        if (event === "sources") {
          setStatus("Writing answer…")
          updateLast(t => ({ ...t, sources: data.sources }))
        }
        if (event === "delta") updateLast(t => ({ ...t, answer: t.answer + (data.text ?? "") }))
      })
    } catch (err) {
      setTurns(list => list.slice(0, -1)); setQuestion(query); setError(String(err))
    } finally { setBusy(false); setStatus("") }
  }
  function newChat() {
    const id = crypto.randomUUID()
    localStorage.setItem("policylens.session", id)
    setSession(id); setTurns([]); setQuestion(""); setError("")
  }
  return <div className="shell">
    <header><div className="brand"><span className="mark" aria-hidden="true">P</span>PolicyLens</div>
      <button className="outline" disabled={busy || loading} onClick={newChat}>+ New chat</button></header>
    <div className="layout"><Library sources={sources} reload={reload}/>
      <main><div className="feed"><h1>Research desk</h1>
        {loading && <p role="status">Loading workspace…</p>}
        {!loading && !turns.length && <div className="empty"><h2>What do your documents say?</h2>
          <p>Ask a question about a policy, a research note, or a guide in your library.</p></div>}
        {turns.map((t,i) => <article key={i}><h3>{t.question}</h3>
          <p className="whitespace-pre-wrap break-words">{t.answer}</p>
          {!!t.sources?.length && <details><summary>Retrieved sources ({t.sources.length})</summary>
            <ul>{t.sources.map(s => <li key={s}>{s}</li>)}</ul></details>}</article>)}
        <div ref={bottom}/></div>
        <form className="composer" onSubmit={send}>
          {error && <p role="alert">{error}</p>}
          <p role="status">{status}</p>
          <label htmlFor="question">Your question</label>
          <textarea id="question" maxLength={4000} rows={2} placeholder="Ask about your documents…" value={question}
            onChange={e => setQuestion(e.target.value)}/>
          <div className="flex items-center justify-between gap-4"><label className="toggle">
            <input type="checkbox" checked={advanced} disabled={busy} onChange={e => setAdvanced(e.target.checked)}/> Multi-query search</label>
            <button className="primary" disabled={busy || loading || !sources.length || !question.trim()}>{busy ? "Answering…" : "Ask question ↗"}</button></div>
        </form>
      </main></div></div>
}
