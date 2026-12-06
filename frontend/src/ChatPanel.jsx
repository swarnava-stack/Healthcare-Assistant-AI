import { useRef, useState } from "react";
import { api } from "./api";

const EXAMPLES = [
  "age 21, mild fever, cough for 2 days",
  "I have breathlessness and chest pain",
  "sore throat and runny nose, no fever",
];

export default function ChatPanel() {
  const [messages, setMessages] = useState([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const history = useRef([]);

  async function send(value) {
    const msg = (value ?? text).trim();
    if (!msg || busy) return;

    setMessages((m) => [...m, { role: "user", content: msg }]);
    setText("");
    setBusy(true);

    try {
      const res = await api("/chat", {
        method: "POST",
        body: JSON.stringify({
          message: msg,
          history: history.current.slice(-6),
          symptoms: [msg],
        }),
      });

      setMessages((m) => [...m, {
        role: "assistant",
        content: res.reply,
        triage: res.triage,
        confidence: res.confidence,
        method: res.confidence_method,
        abstained: res.abstained,
        disclaimer: res.disclaimer,
        mode: res.mode,
      }]);

      history.current.push(
        { role: "user", content: msg },
        { role: "assistant", content: res.reply },
      );
    } catch (err) {
      setMessages((m) => [...m, {
        role: "assistant",
        content: `Could not reach the assistant: ${err.message}`,
        abstained: true,
      }]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="card">
      <h2>Ask a health question</h2>
      <p className="muted">
        General information only. No medicines or dosages are suggested.
      </p>

      <div className="thread">
        {messages.length === 0 && (
          <div className="examples">
            <p className="muted small">Try one of these:</p>
            {EXAMPLES.map((ex) => (
              <button key={ex} className="chip" onClick={() => send(ex)} disabled={busy}>
                {ex}
              </button>
            ))}
          </div>
        )}

        {messages.map((m, i) => (
          <div key={i} className={`bubble ${m.role}`}>
            {m.triage?.urgent && (
              <div className="alert">⚠ Warning signs — needs a clinician today</div>
            )}
            <p style={{ whiteSpace: "pre-wrap" }}>{m.content}</p>
            {m.confidence != null && (
              <span className="meta">
                confidence {Math.round(m.confidence * 100)}%
                {m.abstained ? " · withheld" : ""}
                {m.mode === "offline" ? " · offline mode" : ""}
              </span>
            )}
          </div>
        ))}

        {busy && <div className="bubble assistant muted">thinking…</div>}
      </div>

      <form onSubmit={(e) => { e.preventDefault(); send(); }} className="row">
        <input value={text} onChange={(e) => setText(e.target.value)}
               placeholder="Describe your symptoms…" />
        <button disabled={busy || !text.trim()}>Send</button>
      </form>

      {messages.length > 0 && (
        <p className="disclaimer">
          {messages[messages.length - 1].disclaimer ||
            "General health information, not medical advice."}
        </p>
      )}
    </section>
  );
}
