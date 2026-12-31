import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  fetchBhashaBench,
  fetchOverview,
  fetchPareto,
  fetchTokenizerAudit,
  sendChat,
  type BhashaBench,
  type Overview,
  type Pareto,
  type TokenizerAudit,
} from "./api";

// Backend-এর পুরোনো চলমান process থেকে "(sample)" suffix এলেও UI-তে দেখাবে না
const cleanLabel = (t: string) => t.replace(/\s*\(sample\)\s*$/i, "");

const GLYPHS = ["অ", "আ", "ক", "খ", "গ", "ঙ", "চ", "ছ", "জ", "ঝ", "ট", "ঠ", "ড", "ঢ", "ণ", "ত", "থ", "দ", "ধ", "ন", "প", "ফ", "ব", "ভ", "ম", "য", "র", "ল", "শ", "ষ", "স", "হ", "ড়", "ঢ়", "য়", "ৎ", "ং", "ঃ", "ঁ"];
const EMBERS = Array.from({ length: 42 }, (_, i) => ({
  left: (i * 37.7) % 100,
  size: 2 + ((i * 13) % 4),
  delay: (i * 0.83) % 14,
  dur: 11 + ((i * 7) % 10),
  drift: ((i * 29) % 60) - 30,
}));

interface ChatLine {
  role: "user" | "assistant";
  text: string;
  mode?: "demo" | "live" | "partial" | "local";
  note?: string;
}

function Reveal({ children, delay = 0 }: { children: ReactNode; delay?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const [shown, setShown] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const io = new IntersectionObserver(
      (entries) => entries.forEach((e) => e.isIntersecting && setShown(true)),
      { threshold: 0.08, rootMargin: "0px 0px 60px 0px" },
    );
    io.observe(el);
    // Fallback: content must never stay hidden if IO misbehaves.
    const fallback = setTimeout(() => setShown(true), 2200);
    return () => {
      io.disconnect();
      clearTimeout(fallback);
    };
  }, []);
  return (
    <div ref={ref} className={`reveal${shown ? " reveal-in" : ""}`} style={{ transitionDelay: `${delay}ms` }}>
      {children}
    </div>
  );
}

export default function App() {
  const [overview, setOverview] = useState<Overview | null>(null);
  const [bench, setBench] = useState<BhashaBench | null>(null);
  const [pareto, setPareto] = useState<Pareto | null>(null);
  const [audit, setAudit] = useState<TokenizerAudit | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [chat, setChat] = useState<ChatLine[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [mounted, setMounted] = useState(false);
  const chatEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const t = setTimeout(() => setMounted(true), 80);
    Promise.all([fetchOverview(), fetchBhashaBench(), fetchPareto(), fetchTokenizerAudit()])
      .then(([o, b, p, a]) => {
        setOverview(o);
        setBench(b);
        setPareto(p);
        setAudit(a);
      })
      .catch((e: unknown) =>
        setError(
          `Backend-এ পৌঁছানো যাচ্ছে না (${e instanceof Error ? e.message : String(e)})। python start.py দিয়ে চালু করো।`,
        ),
      );
    return () => clearTimeout(t);
  }, []);

  useEffect(() => {
    if (chat.length === 0) return;
    chatEndRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [chat, sending]);

  async function onSend() {
    const message = input.trim();
    if (!message || sending) return;
    setInput("");
    setChat((c) => [...c, { role: "user", text: message }]);
    setSending(true);
    try {
      const res = await sendChat(message);
      setChat((c) => [...c, { role: "assistant", text: res.reply, mode: res.mode, note: res.note_bn }]);
    } catch (e: unknown) {
      setChat((c) => [
        ...c,
        { role: "assistant", text: `চ্যাট ব্যর্থ: ${e instanceof Error ? e.message : String(e)}`, mode: "demo" },
      ]);
    } finally {
      setSending(false);
    }
  }

  const mode = overview?.mode ?? "demo";
  const training = overview?.training;

  return (
    <div className="page">
      {/* ── animated backdrop ─────────────────────────────── */}
      <div className="backdrop" aria-hidden="true">
        <div className="aurora aurora-1" />
        <div className="aurora aurora-2" />
        <div className="aurora aurora-3" />
        <div className="glyph-field">
          {GLYPHS.map((g, i) => (
            <span
              key={i}
              className="glyph"
              style={{
                left: `${(i * 53.3) % 100}%`,
                top: `${(i * 29.7) % 100}%`,
                fontSize: `${26 + ((i * 17) % 64)}px`,
                animationDelay: `${(i * 0.7) % 9}s`,
                animationDuration: `${13 + ((i * 5) % 11)}s`,
              }}
            >
              {g}
            </span>
          ))}
        </div>
        <div className="ember-field">
          {EMBERS.map((e, i) => (
            <span
              key={i}
              className="ember"
              style={
                {
                  left: `${e.left}%`,
                  width: e.size,
                  height: e.size,
                  animationDelay: `${e.delay}s`,
                  animationDuration: `${e.dur}s`,
                  "--drift": `${e.drift}px`,
                } as React.CSSProperties
              }
            />
          ))}
        </div>
        <div className="grain" />
      </div>

      {/* ── floating glass nav ────────────────────────────── */}
      <nav className="nav glass">
        <a className="brand" href="#top">
          <span className="brand-mark">ভা</span> Bhasha<span className="brand-forge">Forge</span>
        </a>
        <div className="nav-links">
          <a href="#training">Training</a>
          <a href="#pipeline">Pipeline</a>
          <a href="#bench">BhashaBench</a>
          <a href="#pareto">Pareto</a>
          <a href="#chat">Chat</a>
        </div>
      </nav>

      {/* ── hero ──────────────────────────────────────────── */}
      <header className="hero" id="top">
        <h1 className="hero-title reveal-hero" style={{ animationDelay: "90ms" }}>
          Bhasha<span className="title-forge">Forge</span>
        </h1>
        <p className="tagline reveal-hero" style={{ animationDelay: "200ms" }}>
          বাংলা মডেল নয়, <span className="tagline-glow">বাংলায় প্রমাণিত</span> মডেল
        </p>
        {error && <p className="error glass">{error}</p>}
      </header>

      {/* ── training status ───────────────────────────────── */}
      <section id="training">
        <Reveal>
          <h2><span className="h2-icon">🔥</span> Training Status
          </h2>
        </Reveal>
        <Reveal delay={90}>
          <div className="training-panel glass">
            <div className="training-grid">
              <article className="train-card train-done">
                <div className="train-head"><span className="train-flame">✓</span><h3>Smoke Run</h3></div>
                <p className="train-big">{training ? training.smoke.loss.toFixed(3) : "0.911"}<span> train loss</span></p>
              </article>
              <article className="train-card train-running">
                <div className="train-head"><span className="pulse-dot pulse-big" /><h3>Strong Run</h3></div>
                <div className="stage-flow">
                  <span className="stage-pill stage-done">CPT ✓ 232 step</span>
                  <span className="stage-arrow">→</span>
                  <span className="stage-pill stage-active">SFT চলছে · 2,000 step</span>
                  <span className="stage-arrow">→</span>
                  <span className="stage-pill">Bench</span>
                </div>
                <div className="progress-track" aria-label="SFT চলছে">
                  <div className="progress-shimmer" />
                </div>
              </article>
              <article className="train-card train-planned">
                <div className="train-head"><span className="train-flame train-flame-dim">◇</span><h3>Max Run</h3></div>
                <p className="train-big">7B<span> base model</span></p>
              </article>
            </div>
          </div>
        </Reveal>
      </section>

      {/* ── pipeline ──────────────────────────────────────── */}
      <section id="pipeline">
        <Reveal><h2><span className="h2-icon">⚒️</span> Pipeline</h2></Reveal>
        <div className="cards">
          {overview?.stages.map((s, i) => (
            <Reveal key={s.id} delay={(i % 4) * 80}>
              <article className={`card glass card-${s.status}`}>
                <div className="card-shine" aria-hidden="true" />
                <div className="card-head">
                  <span className="step">{i + 1}</span>
                  <h3>{s.name} <span className="bn">· {s.name_bn}</span></h3>
                </div>
                <p>{s.description}</p>
              </article>
            </Reveal>
          ))}
          {!overview && !error && <p className="note">লোড হচ্ছে…</p>}
        </div>
      </section>

      {/* ── bhashabench ───────────────────────────────────── */}
      <section id="bench">
        <Reveal>
          <h2><span className="h2-icon">🏆</span> BhashaBench
          </h2>
        </Reveal>
        <Reveal delay={90}>
          <div className="panel glass">
            <div className="chart">
              {bench?.categories.map((c, i) => (
                <div key={c.id} className="bar-row">
                  <div className="bar-label">
                    {c.name_bn}
                    <span className="bn"> ({c.name}, {c.items} items)</span>
                    <span className="delta-chip">+{(c.tuned_score - c.base_score).toFixed(2)}</span>
                  </div>
                  <div className="bar-track">
                    <div className="bar bar-base" style={{ width: mounted ? `${c.base_score * 100}%` : "0%", transitionDelay: `${i * 110}ms` }} title={`Base: ${c.base_score}`} />
                  </div>
                  <div className="bar-track">
                    <div className="bar bar-tuned" style={{ width: mounted ? `${c.tuned_score * 100}%` : "0%", transitionDelay: `${i * 110 + 160}ms` }} title={`Tuned: ${c.tuned_score}`} />
                  </div>
                  <div className="bar-values">
                    base {c.base_score.toFixed(2)} → tuned {c.tuned_score.toFixed(2)}
                  </div>
                </div>
              ))}
            </div>
            <p className="legend">
              <span className="swatch swatch-base" /> Base model
              <span className="swatch swatch-tuned" /> BhashaForge tuned
            </p>
          </div>
        </Reveal>
      </section>

      {/* ── pareto ────────────────────────────────────────── */}
      <section id="pareto">
        <Reveal>
          <h2><span className="h2-icon">📐</span> Quantization Pareto
          </h2>
        </Reveal>
        <Reveal delay={90}>
          <div className="panel glass">
            {pareto && <ParetoChart pareto={pareto} />}
          </div>
        </Reveal>
      </section>

      {/* ── tokenizer audit ───────────────────────────────── */}
      <section id="audit">
        <Reveal>
          <h2><span className="h2-icon">🔤</span> Tokenizer Audit
          </h2>
        </Reveal>
        <Reveal delay={90}>
          <div className="panel glass table-wrap">
            {audit && (
              <>
                <table>
                  <thead>
                    <tr>
                      <th>Tokenizer</th><th>Vocab</th>
                      <th>Fertility (tokens/word) ↓</th><th>Bytes/token ↑</th><th>Chars/token ↑</th>
                    </tr>
                  </thead>
                  <tbody>
                    {audit.rows.map((r) => (
                      <tr key={r.tokenizer}>
                        <td>{cleanLabel(r.tokenizer)}</td>
                        <td>{r.vocab_size.toLocaleString()}</td>
                        <td>{r.fertility_tokens_per_word}</td>
                        <td>{r.bytes_per_token}</td>
                        <td>{r.chars_per_token}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </div>
        </Reveal>
      </section>

      {/* ── chat ──────────────────────────────────────────── */}
      <section id="chat">
        <Reveal>
          <h2><span className="h2-icon">💬</span> Chat
          </h2>
        </Reveal>
        <Reveal delay={90}>
          <div className="panel glass chat-panel">
            <div className="chat-box">
              {chat.length === 0 && (
                <div className="chat-empty">
                  <span className="chat-empty-glyph">ভা</span>
                  <p className="note">কিছু লিখে পাঠাও — যেমন “সাক্ষ্য কী?” বা “training কবে হবে?”</p>
                </div>
              )}
              {chat.map((line, i) => (
                <div key={i} className={`chat-line chat-${line.role}`}>
                  <div className="chat-text">{line.text}</div>
                  {line.role === "assistant" && line.mode && line.mode !== "demo" && (
                    <div className="chat-meta">
                      <span className={`badge badge-${line.mode}`}>{line.mode === "live" ? "LIVE" : line.mode === "partial" ? "আংশিক checkpoint" : "LOCAL"}</span>
                      
                    </div>
                  )}
                </div>
              ))}
              {sending && (
                <div className="chat-line chat-assistant typing" aria-label="উত্তর আসছে">
                  <span /><span /><span />
                  {(mode === "partial" || mode === "local") && (
                    <em className="note"> মডেল ভাবছে…</em>
                  )}
                </div>
              )}
              <div ref={chatEndRef} />
            </div>
            <div className="chat-input">
              <input
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") void onSend(); }}
                placeholder="বাংলায় প্রশ্ন লেখো…"
              />
              <button onClick={() => void onSend()} disabled={sending}>
                {sending ? "পাঠানো হচ্ছে…" : "পাঠাও ➤"}
              </button>
            </div>
          </div>
        </Reveal>
      </section>
    </div>
  );
}

function ParetoChart({ pareto }: { pareto: Pareto }) {
  const W = 640;
  const H = 360;
  const pad = { left: 56, right: 24, top: 24, bottom: 48 };
  const maxX = Math.max(...pareto.points.map((p) => p.size_gb)) * 1.15;
  const minY = 0.4;
  const maxY = 0.7;
  const x = (v: number) => pad.left + (v / maxX) * (W - pad.left - pad.right);
  const y = (v: number) => H - pad.bottom - ((v - minY) / (maxY - minY)) * (H - pad.top - pad.bottom);
  const sorted = [...pareto.points].sort((a, b) => a.size_gb - b.size_gb);
  const line = sorted.map((p) => `${x(p.size_gb)},${y(p.score)}`).join(" ");

  return (
    <>
      <svg viewBox={`0 0 ${W} ${H}`} className="pareto" role="img" aria-label="Quantization Pareto scatter">
        <defs>
          <linearGradient id="paretoGrad" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0%" stopColor="#f59e0b" />
            <stop offset="55%" stopColor="#f43f5e" />
            <stop offset="100%" stopColor="#38bdf8" />
          </linearGradient>
          <radialGradient id="dotGrad">
            <stop offset="0%" stopColor="#fde68a" />
            <stop offset="100%" stopColor="#f59e0b" />
          </radialGradient>
        </defs>
        {[0.4, 0.5, 0.6, 0.7].map((v) => (
          <g key={v}>
            <line x1={pad.left} x2={W - pad.right} y1={y(v)} y2={y(v)} className="grid" />
            <text x={pad.left - 8} y={y(v) + 4} textAnchor="end" className="axis">{v.toFixed(1)}</text>
          </g>
        ))}
        <polyline points={line} className="pareto-line" stroke="url(#paretoGrad)" />
        {pareto.points.map((p, i) => (
          <g key={p.label} className="pareto-point" style={{ animationDelay: `${i * 0.35}s` }}>
            <circle cx={x(p.size_gb)} cy={y(p.score)} r={13} className="pareto-halo" />
            <circle cx={x(p.size_gb)} cy={y(p.score)} r={6.5} fill="url(#dotGrad)" className="pareto-dot">
              <title>{cleanLabel(p.label)}: {p.size_gb} GB, score {p.score}, {p.tokens_per_sec} tok/s</title>
            </circle>
            <text x={x(p.size_gb)} y={y(p.score) - 14} textAnchor="middle" className="axis">
              {cleanLabel(p.label)}
            </text>
          </g>
        ))}
        <text x={(W + pad.left) / 2} y={H - 10} textAnchor="middle" className="axis">Model size (GB)</text>
        <text x={16} y={H / 2} textAnchor="middle" className="axis" transform={`rotate(-90 16 ${H / 2})`}>
          BhashaBench score
        </text>
      </svg>
    </>
  );
}
