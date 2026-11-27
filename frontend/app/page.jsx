"use client";
import { useEffect, useMemo, useState } from "react";
import { analyze } from "../lib/api";

const STAGES = ["Informal idea", "Query expansion", "Multi-source search", "Embeddings", "Knowledge graph", "GraphRAG", "Blindspot report"];
const COLS = [["papers", "Papers"], ["patents", "Patents"], ["code", "Code"]];
const EXAMPLES = ["An app that checks if my project idea already exists online", "A chatbot that answers college attendance questions using our PDFs", "Drone that detects crop disease from photos and tells farmers what to spray"];
const avg = (c) => (c.papers + c.patents + c.code) / 3;
const heat = (v) => `hsl(${Math.round(150 - v * 150)} 80% 55%)`;

function Ring({ value, label }) {
  const r = 58, c = 2 * Math.PI * r;
  const gid = `rg-${label.replace(/\s/g, "")}`;
  return (
    <svg width="160" height="160" viewBox="0 0 160 160">
      <defs><linearGradient id={gid}><stop offset="0" stopColor="#7c5cff" /><stop offset="1" stopColor="#22d3ee" /></linearGradient></defs>
      <circle cx="80" cy="80" r={r} className="ring-bg" />
      <circle cx="80" cy="80" r={r} className="ring-fg" stroke={`url(#${gid})`} strokeDasharray={c} strokeDashoffset={c * (1 - value / 100)} />
      <text x="80" y="82" textAnchor="middle" className="ring-t">{value}</text>
      <text x="80" y="102" textAnchor="middle" className="ring-s">{label}</text>
    </svg>
  );
}

function Graph({ data, sel, setSel }) {
  const { nodes, edges } = useMemo(() => {
    const cx = 320, cy = 210, n = data.concepts.length, ns = [], es = [];
    const pos = {};
    data.concepts.forEach((c, i) => {
      const a = (i / n) * 2 * Math.PI - Math.PI / 2;
      pos[c.name] = { x: cx + 115 * Math.cos(a), y: cy + 115 * Math.sin(a), a };
      ns.push({ id: c.name, type: "concept", item: c, ...pos[c.name], r: 18 + avg(c) * 10, color: heat(avg(c)) });
      es.push({ x1: cx, y1: cy, x2: pos[c.name].x, y2: pos[c.name].y });
    });
    data.overlaps.forEach((o, i) => {
      const links = o.concepts.filter((k) => pos[k]);
      const a = links.length ? links.reduce((s, k) => s + pos[k].a, 0) / links.length + (i % 2 ? 0.18 : -0.18) : (i / data.overlaps.length) * 6.28;
      const p = { x: cx + 190 * Math.cos(a), y: cy + 185 * Math.sin(a) };
      ns.push({ id: "s" + i, type: "source", item: o, ...p, r: 9, color: { arxiv: "#fb923c", patent: "#facc15", github: "#4ade80" }[o.source] || "#aaa" });
      links.forEach((k) => es.push({ x1: pos[k].x, y1: pos[k].y, x2: p.x, y2: p.y, dim: true }));
    });
    return { nodes: ns, edges: es };
  }, [data]);
  return (
    <svg viewBox="0 0 640 420" className="graph">
      {edges.map((e, i) => <line key={i} {...e} className={e.dim ? "edge dim" : "edge"} />)}
      <circle cx="320" cy="210" r="26" className="core" />
      <text x="320" y="214" textAnchor="middle" className="gt">YOUR IDEA</text>
      {nodes.map((n) => (
        <g key={n.id} className={"node" + (sel?.id === n.id ? " act" : "")} onClick={() => setSel(n)}>
          <circle cx={n.x} cy={n.y} r={n.r} fill={n.color} fillOpacity=".25" stroke={n.color} strokeWidth="2" />
          {n.type === "concept" && <text x={n.x} y={n.y + n.r + 14} textAnchor="middle" className="gl">{n.id}</text>}
        </g>))}
    </svg>
  );
}

function Detail({ sel }) {
  if (!sel) return <p className="muted">Click any node in the graph to inspect it.</p>;
  if (sel.type === "concept") {
    const c = sel.item, a = avg(c);
    return (<div><span className="tag" style={{ color: heat(a) }}>{a > 0.6 ? "Heavily covered" : a > 0.3 ? "Partly explored" : "Uncharted"}</span>
      <h4>{c.name}</h4><p className="muted">Novelty {Math.round((1 - a) * 100)}%</p>
      {COLS.map(([k, l]) => <Bar key={k} label={l} v={c[k]} />)}</div>);
  }
  const o = sel.item;
  return (<div><span className={`tag ${o.source}`}>{o.source}</span><h4>{o.title}</h4>
    <p className="muted">Similarity {Math.round(o.similarity * 100)}%</p>
    <a className="btn2" href={o.url} target="_blank" rel="noreferrer">Open source ↗</a></div>);
}

const Bar = ({ label, v, color }) => (
  <div className="bar"><span>{label}</span><div><i style={{ width: `${v * 100}%`, background: color || heat(v) }} /></div><b>{Math.round(v * 100)}%</b></div>
);

export default function Home() {
  const [idea, setIdea] = useState("");
  const [loading, setLoading] = useState(false);
  const [step, setStep] = useState(0);
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [sel, setSel] = useState(null);
  const [filter, setFilter] = useState("all");

  useEffect(() => {
    const m = (e) => { document.documentElement.style.setProperty("--mx", e.clientX + "px"); document.documentElement.style.setProperty("--my", e.clientY + "px"); };
    window.addEventListener("mousemove", m); return () => window.removeEventListener("mousemove", m);
  }, []);

  async function run() {
    if (idea.trim().length < 15) return setErr("Describe your idea in a bit more detail (15+ characters).");
    setErr(""); setData(null); setLoading(true); setStep(0); setSel(null); setFilter("all");
    const t = setInterval(() => setStep((s) => Math.min(s + 1, STAGES.length - 1)), 480);
    try { setData(await analyze(idea)); setTimeout(() => document.getElementById("results")?.scrollIntoView({ behavior: "smooth" }), 100); }
    catch (e) { setErr(e.message || "Something went wrong."); }
    finally { clearInterval(t); setLoading(false); }
  }

  const colAvg = (k) => data ? data.concepts.reduce((s, c) => s + c[k], 0) / Math.max(1, data.concepts.length) : 0;
  const verdict = data ? (data.score >= 70 ? "Largely novel" : data.score >= 40 ? "Partially explored" : "Heavily covered") : "";

  return (
    <>
      <div className="spot" /><div className="gridbg" />
      <nav className="nav">
        <b className="logo"><span className="dot" />CogniGap</b>
      </nav>

      <header className="hero">
        <h1>Is your idea <em>actually</em> new?</h1>
        <p>Describe your project in everyday language. CogniGap translates it into research vocabulary, scans papers, patents and open-source code, then maps exactly where you overlap — and where you stand alone.</p>
      </header>

      <section id="analyze" className="card input">
        <textarea value={idea} onChange={(e) => setIdea(e.target.value)} rows={5} placeholder="Describe your project idea in plain English…" />
        <div className="ex">{EXAMPLES.map((x) => <button key={x} className="chipbtn" onClick={() => setIdea(x)}>{x.slice(0, 44)}…</button>)}</div>
        <div className="row"><span className="err">{err || `${idea.length} characters`}</span><button onClick={run} disabled={loading}>{loading ? "Analyzing…" : "Detect overlap →"}</button></div>
      </section>

      {loading && (
        <section className="card pipe">
          {STAGES.map((s, i) => <div key={s} className={i < step ? "st done" : i === step ? "st on" : "st"}><i>{i < step ? "✓" : i + 1}</i><span>{s}</span></div>)}
        </section>
      )}

      {data && (
        <section id="results" className="results">
          {/* ── Verdict ── */}
          <div className="rhead"><div><h2>{verdict}</h2><p className="muted">{data.concepts.length} concepts · {data.overlaps.length} overlapping works · {data.gaps.length} gaps found</p></div></div>

          {/* ── Dual Originality Scoring ── */}
          <div className="dual-rings">
            <div className="card center">
              <h3>Global Originality</h3>
              <Ring value={data.globalScore} label="GLOBAL" />
              {COLS.map(([k, l]) => <Bar key={k} label={l} v={colAvg(k)} />)}
              <p className="muted" style={{marginTop: 8}}>Compared against papers, patents &amp; code worldwide</p>
            </div>
            <div className="card center">
              <h3>Local Originality</h3>
              <Ring value={data.localScore} label="LOCAL" />
              {data.localMatches?.slice(0, 3).map((f) => <Bar key={f.filename} label={f.filename} v={f.similarity} />)}
              <p className="muted" style={{marginTop: 12}}>Compared against {data.localFiles || "your"} local knowledge base files</p>
            </div>
          </div>

          {/* ── Queries + Gaps ── */}
          <div className="grid2">
            <div className="card"><h3>Formal technical queries</h3>{data.queries.map((q, i) => <div key={q} className="chip"><b>Q{i + 1}</b>{q}</div>)}</div>
            <div className="card"><h3>✦ Uncharted territory</h3>{data.gaps.map((g) => <div key={g} className="gap">{g}</div>)}</div>
          </div>

          {/* ── Blindspot Matrix ── */}
          <div className="card"><h3>Blindspot Matrix</h3><p className="muted">Red = heavily explored · Green = uncharted</p>
            <div className="matrix"><div />{COLS.map(([, l]) => <div key={l} className="mh">{l}</div>)}
              {data.concepts.map((c) => (<><div key={c.name} className="mr">{c.name}</div>
                {COLS.map(([k]) => <div key={c.name + k} className="cell" style={{ background: heat(c[k]) + "30", border: `1px solid ${heat(c[k])}`, color: heat(c[k]) }}>{Math.round(c[k] * 100)}%</div>)}</>))}</div>
          </div>

          {/* ── Knowledge Graph + Inspector ── */}
          <div className="grid2g">
            <div className="card"><h3>Knowledge graph · overlap map</h3><Graph data={data} sel={sel} setSel={setSel} />
              <div className="legend"><span><i style={{ background: "#fb923c" }} />ArXiv</span><span><i style={{ background: "#facc15" }} />Patent</span><span><i style={{ background: "#4ade80" }} />GitHub</span></div></div>
            <div className="card"><h3>Inspector</h3><Detail sel={sel} /></div>
          </div>

          {/* ── Sources ── */}
          <div className="card"><h3>Overlapping Sources</h3>
            <div className="filters">{["all", "arxiv", "patent", "github"].map((f) => <button key={f} className={f === filter ? "tb on" : "tb"} onClick={() => setFilter(f)}>{f}</button>)}</div>
            {data.overlaps.filter((o) => filter === "all" || o.source === filter).sort((a, b) => b.similarity - a.similarity).map((o) => (
              <a key={o.title} href={o.url} target="_blank" rel="noreferrer" className="ov"><span className={`tag ${o.source}`}>{o.source}</span><span className="ot">{o.title}</span>
                <div className="mini"><i style={{ width: `${o.similarity * 100}%`, background: heat(o.similarity) }} /></div><b>{Math.round(o.similarity * 100)}%</b></a>))}
          </div>

          {/* ── Project Insights & Viability Assessment ── */}
          {data.insights && (
            <div className="card">
              <div className="sec-head"><h3>Project Insights &amp; Viability Assessment</h3><span className="sec-badge">ADVISORY</span></div>
              <div className="insights-grid">
                <div className="insight-col">
                  <h4 className="ins-title ok">✓ Project Strengths</h4>
                  {(data.insights.pros || []).length ? data.insights.pros.map((p, i) => (
                    <div key={i} className="ins-item">
                      <div className="ins-name">{p.icon} {p.title}</div>
                      <p className="muted">{p.detail}</p>
                    </div>
                  )) : <p className="muted">No specific strengths highlighted.</p>}
                </div>
                <div className="insight-col">
                  <h4 className="ins-title warn">⚠ Concerns &amp; Challenges</h4>
                  {(data.insights.cons || []).length ? data.insights.cons.map((c, i) => (
                    <div key={i} className="ins-item">
                      <div className="ins-name">{c.icon} {c.title}</div>
                      <p className="muted">{c.detail}</p>
                    </div>
                  )) : <p className="muted">No major overlap concerns detected.</p>}
                </div>
              </div>
              {data.insights.recommendation && (
                <div className="rec-banner">
                  <div><b className="rec-label">Recommendation:</b> {data.insights.recommendation}</div>
                  {data.insights.recommendation_detail && <p className="muted">{data.insights.recommendation_detail}</p>}
                </div>
              )}
            </div>
          )}

          {/* ── Gap Finder · Uncharted Opportunities ── */}
          <div className="card">
            <div className="sec-head"><h3>Gap Finder · Uncharted Opportunities</h3><span className="sec-badge">OPPORTUNITIES</span></div>
            <p className="muted" style={{marginBottom: 14}}>Identified gaps where existing literature and repositories are sparse:</p>
            {data.gaps.map((g) => <div key={g} className="gap">{g}</div>)}
          </div>

          {/* ── Local Workspace Matches ── */}
          <div className="card">
            <div className="sec-head"><h3>Local Workspace Matches</h3><span className="sec-badge">INTERNAL SIMILARITY</span></div>
            {data.localMatches?.length ? data.localMatches.map((m) => (
              <div key={m.filename} className="local-item">
                <div className="local-top">
                  <span className={`status-pill ${m.similarity >= 0.6 ? "high" : m.similarity >= 0.25 ? "med" : "low"}`}>{m.status || "ORIGINAL"}</span>
                  <b>{Math.round((m.similarity || 0) * 100)}%</b>
                </div>
                <div className="local-name">{m.filename}</div>
                {m.snippet && <p className="muted">{m.snippet}</p>}
              </div>
            )) : <p className="muted">No local workspace files indexed yet.</p>}
          </div>
        </section>
      )}

      <footer>CogniGap · Capstone 2026–27 · MIT WPU · Group 24</footer>
    </>
  );
}
