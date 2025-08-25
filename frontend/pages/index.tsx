import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'

type Source = { source: string; score?: number; snippet: string }
type Message = { role: 'user' | 'assistant'; content: string; sources?: Source[] }

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([
    { role: 'assistant', content: 'Hi! Ask anything about your GitHub repos.' },
  ])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [model, setModel] = useState<string>('gpt-4o-mini')
  const [temperature, setTemperature] = useState<number>(0.1)
  const listRef = useRef<HTMLDivElement>(null)

  const backendUrl = process.env.NEXT_PUBLIC_BACKEND_URL || 'http://localhost:8000'

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight })
  }, [messages])

  // Load saved settings (model/temp) on mount
  useEffect(() => {
    try {
      const savedModel = typeof window !== 'undefined' ? localStorage.getItem('chat_model') : null
      if (savedModel) setModel(savedModel)
      const savedTemp = typeof window !== 'undefined' ? localStorage.getItem('chat_temperature') : null
      if (savedTemp) setTemperature(parseFloat(savedTemp))
    } catch {}
  }, [])

  useEffect(() => {
    try {
      if (typeof window !== 'undefined') {
        localStorage.setItem('chat_model', model)
        localStorage.setItem('chat_temperature', String(temperature))
      }
    } catch {}
  }, [model, temperature])

  function CodeBlock({ code, lang }: { code: string; lang?: string }) {
    const [copied, setCopied] = useState(false)
    async function onCopy() {
      try {
        await navigator.clipboard.writeText(code)
        setCopied(true)
        setTimeout(() => setCopied(false), 1200)
      } catch {}
    }
    return (
      <div style={{ position: 'relative', background: '#0f172a', borderRadius: 8, overflow: 'hidden', border: '1px solid #111827' }}>
        <button onClick={onCopy} style={{ position: 'absolute', top: 8, right: 8, fontSize: 12, padding: '6px 8px', borderRadius: 6, border: '1px solid #334155', background: '#111827', color: '#e5e7eb', cursor: 'pointer' }}>
          {copied ? 'Copied' : 'Copy'}
        </button>
        <pre style={{ margin: 0, padding: 12, color: '#e5e7eb', overflowX: 'auto' }}>
          <code className={lang ? `language-${lang}` : undefined}>{code}</code>
        </pre>
      </div>
    )
  }

  async function onSend(e: React.FormEvent) {
    e.preventDefault()
    const question = input.trim()
    if (!question || loading) return
    setLoading(true)
    setMessages((prev) => [...prev, { role: 'user', content: question }])
    setInput('')
    try {
      const res = await fetch(`${backendUrl}/query_stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'Accept': 'text/event-stream' },
        body: JSON.stringify({ question, top_k: 6, temperature, model }),
      })
      if (!res.body) throw new Error('No stream')
      const reader = res.body.getReader()
      const decoder = new TextDecoder()
      let assistant = ''
      let sources: Source[] | undefined
      setMessages((prev) => [...prev, { role: 'assistant', content: '' }])
      while (true) {
        const { value, done } = await reader.read()
        if (done) break
        const chunk = decoder.decode(value, { stream: true })
        for (const evt of chunk.split(/\n\n/)) {
          if (!evt) continue
          if (evt.includes('event:sources')) {
            const m = evt.match(/data:([\s\S]*)/)
            if (m && m[1]) {
              try { sources = JSON.parse(m[1]) } catch {}
            }
            continue
          }
          if (evt.startsWith('data:')) {
            const payload = evt.slice(5)
            if (payload.startsWith('[') || payload.startsWith('{')) {
              try { sources = JSON.parse(payload) } catch {}
            } else {
              assistant += payload
              setMessages((prev) => {
                const copy = [...prev]
                copy[copy.length - 1] = { role: 'assistant', content: assistant, sources }
                return copy
              })
            }
          }
        }
      }
    } catch (err) {
      setMessages((prev) => [...prev, { role: 'assistant', content: 'Error querying backend.' }])
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ height: '100vh', display: 'flex', flexDirection: 'column', fontFamily: 'Inter, system-ui, sans-serif' }}>
      <header style={{ padding: '12px 16px', borderBottom: '1px solid #eee', display: 'flex', alignItems: 'center', gap: 12, justifyContent: 'space-between' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <div style={{ width: 8, height: 8, borderRadius: 4, background: '#10b981' }} />
          <strong>GitHub RAG Assistant</strong>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <select value={model} onChange={(e) => setModel(e.target.value)} style={{ padding: '6px 8px', borderRadius: 8, border: '1px solid #e5e7eb' }}>
            <option value="gpt-4o-mini">gpt-4o-mini</option>
            <option value="gpt-4o">gpt-4o</option>
            <option value="gpt-4.1-mini">gpt-4.1-mini</option>
          </select>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <label style={{ fontSize: 12, color: '#6b7280' }}>temp</label>
            <input type="range" min={0} max={1} step={0.05} value={temperature} onChange={(e) => setTemperature(parseFloat(e.target.value))} />
            <span style={{ fontSize: 12, width: 28, textAlign: 'right', color: '#111' }}>{temperature.toFixed(2)}</span>
          </div>
          <button
            onClick={() => setMessages([{ role: 'assistant', content: 'Hi! Ask anything about your GitHub repos.' }])}
            style={{ padding: '6px 10px', borderRadius: 8, border: '1px solid #e5e7eb', background: '#fff', cursor: 'pointer' }}
          >
            New chat
          </button>
        </div>
      </header>
      <div ref={listRef} style={{ flex: 1, overflowY: 'auto', padding: '16px', background: '#fafafa' }}>
        <div style={{ maxWidth: 860, margin: '0 auto', display: 'grid', gap: 12 }}>
          {messages.map((m, idx) => (
            <div key={idx} style={{ display: 'flex', justifyContent: m.role === 'user' ? 'flex-end' : 'flex-start' }}>
              <div
                style={{
                  maxWidth: '85%',
                  padding: '12px 14px',
                  borderRadius: 12,
                  background: m.role === 'user' ? '#3b82f6' : '#ffffff',
                  color: m.role === 'user' ? '#fff' : '#111',
                  border: m.role === 'user' ? 'none' : '1px solid #eee',
                  boxShadow: '0 1px 2px rgba(0,0,0,0.04)'
                }}
              >
                <div style={{ whiteSpace: 'pre-wrap' }}>
                  <ReactMarkdown
                    components={{
                      code({ inline, className, children }) {
                        const txt = String(children)
                        const langMatch = /language-(\w+)/.exec(className || '')
                        if (inline) {
                          return <code className={className}>{children}</code>
                        }
                        return <CodeBlock code={txt} lang={langMatch?.[1]} />
                      },
                    }}
                  >
                    {m.content}
                  </ReactMarkdown>
                </div>
                {m.role === 'assistant' && m.sources && m.sources.length > 0 && (
                  <div style={{ marginTop: 10, borderTop: '1px solid #f0f0f0', paddingTop: 8 }}>
                    <div style={{ fontSize: 12, color: '#6b7280', marginBottom: 6 }}>Retrieved context</div>
                    <div style={{ display: 'grid', gap: 8 }}>
                      {m.sources.map((s, i) => (
                        <div key={i} style={{ background: '#f9fafb', border: '1px solid #eef0f3', borderRadius: 8, padding: 8 }}>
                          <div style={{ fontSize: 12, fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>{s.source}</div>
                          <div style={{ fontSize: 11, color: '#6b7280' }}>score: {typeof s.score === 'number' ? s.score.toFixed(3) : 'n/a'}</div>
                          <div style={{ fontSize: 12, marginTop: 4, whiteSpace: 'pre-wrap' }}>{s.snippet}</div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ))}
          {loading && (
            <div style={{ display: 'flex', gap: 8, alignItems: 'center', color: '#6b7280', fontSize: 14 }}>
              <div className="dot" style={{ width: 6, height: 6, background: '#9ca3af', borderRadius: 3 }} />
              Thinking…
            </div>
          )}
        </div>
      </div>
      <form onSubmit={onSend} style={{ padding: 12, borderTop: '1px solid #eee', background: '#fff' }}>
        <div style={{ maxWidth: 860, margin: '0 auto', display: 'flex', gap: 8 }}>
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={loading ? 'Waiting for response…' : 'Type your message…'}
            disabled={loading}
            style={{
              flex: 1,
              padding: '12px 14px',
              borderRadius: 10,
              border: '1px solid #e5e7eb',
              outline: 'none',
              fontSize: 15,
            }}
          />
          <button
            disabled={loading || !input.trim()}
            style={{
              padding: '12px 16px',
              borderRadius: 10,
              background: loading || !input.trim() ? '#9ca3af' : '#111827',
              color: '#fff',
              border: 'none',
              cursor: loading || !input.trim() ? 'not-allowed' : 'pointer',
            }}
          >
            Send
          </button>
        </div>
      </form>
    </div>
  )
}


