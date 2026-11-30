import { useState, type FormEvent } from "react"
import { post, request, type Source } from "./api"

export default function Library({ sources, reload }: { sources: Source[]; reload: () => Promise<void> }) {
  const [open, setOpen] = useState(false)
  const [name, setName] = useState("")
  const [text, setText] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  async function add(event: FormEvent) {
    event.preventDefault()
    setBusy(true)
    setError("")
    try {
      await request("/documents", post({ source: name, text }))
      await reload()
      setName(""); setText(""); setOpen(false)
    } catch (err) { setError(String(err)) }
    finally { setBusy(false) }
  }
  return <aside className="sidebar">
    <div className="flex items-center justify-between"><h2>Document library</h2><span className="count">{sources.length}</span></div>
    <button className="outline w-full mt-4" onClick={() => setOpen(!open)} disabled={busy}>{open ? "Close form" : "+ Add document"}</button>
    {open && <form onSubmit={add} className="panel grid gap-3 my-4">
      <label>Source name<input required maxLength={160} value={name} onChange={e => setName(e.target.value)} placeholder="equipment-policy.md"/></label>
      <label>Document text<textarea required maxLength={250000} rows={6} value={text} onChange={e => setText(e.target.value)}/></label>
      <button className="primary" disabled={busy || !name.trim() || !text.trim()}>{busy ? "Indexing…" : "Index document"}</button>
      {error && <p role="alert">{error}</p>}
    </form>}
    <ul className="mt-5">{sources.map(s => <li key={s.source} className="source-row">
      <span aria-hidden="true">▤</span><div className="min-w-0"><strong className="break-words">{s.source}</strong>
      <small>{s.chunks} {s.chunks === 1 ? "chunk" : "chunks"}</small></div></li>)}</ul>
    {!sources.length && <p className="muted mt-5">Add your first document to start researching.</p>}
  </aside>
}
