// ===== CogniGap API layer — the ONLY file to edit when connecting your backend =====
// .env.local -> NEXT_PUBLIC_API_URL=http://<backend-ip>:8000   (empty = demo data)
const BASE = process.env.NEXT_PUBLIC_API_URL || "";
const ENDPOINT = "/analyze"; // your FastAPI route

function normalize(d) {
  const det = d.details ?? {};
  return {
    queries: d.expanded_queries ?? d.queries ?? [],
    score: Math.round(d.originality_score ?? d.score ?? 0),
    globalScore: Math.round(det.global_originality_score ?? d.originality_score ?? d.score ?? 0),
    localScore: Math.round(det.local_originality_score ?? 100),
    localFiles: det.local_file_count ?? 0,
    localMatches: det.local_similar_files ?? [],
    insights: det.insights ?? null,
    concepts: (d.concepts ?? d.matrix ?? []).map((c) => ({ name: c.name, papers: c.papers ?? 0, patents: c.patents ?? 0, code: c.code ?? 0 })),
    overlaps: (d.overlaps ?? []).map((o) => ({ ...o, concepts: o.concepts ?? [], url: o.url ?? "#" })),
    gaps: d.gaps ?? [],
  };
}

export async function analyze(idea) {
  if (!BASE) return mock();
  const res = await fetch(BASE + ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ idea }),
  });
  if (!res.ok) throw new Error(`Backend error ${res.status}`);
  return normalize(await res.json());
}

const mock = () => new Promise((r) => setTimeout(() => r(normalize({
  expanded_queries: [
    "retrieval-augmented generation over heterogeneous knowledge graphs",
    "multi-hop reasoning for prior-art novelty assessment",
    "semantic vocabulary normalization via large language models",
  ],
  originality_score: 68,
  details: {
    global_originality_score: 64,
    local_originality_score: 96,
    local_file_count: 2,
    local_similar_files: [
      { filename: "research_notes.md", similarity: 0.04, status: "Original", snippet: "Sample Research Notes IoT Edge Computing Security focusing on hardware security modules and edge anomaly detection." },
      { filename: "sample_code.py", similarity: 0.02, status: "Original", snippet: "IoT Network Security Monitor using ATECC608A and ML-based intrusion detection on ESP32 edge computing platform." },
    ],
    insights: {
      recommendation: "🟡 PROCEED WITH CAUTION — Differentiation needed.",
      recommendation_detail: "Core building blocks already exist, but you can stand out by targeting the Blindspot Matrix gaps.",
      pros: [
        { icon: "📚", title: "Research-Backed Field", detail: "Found related academic papers, meaning the field is active and relevant." },
        { icon: "💡", title: "Room for Innovation", detail: "Found 3 uncharted opportunities across papers, patents, and code." },
        { icon: "🔬", title: "Fresh Perspective", detail: "Your idea is very different from your existing local workspace files." },
      ],
      cons: [
        { icon: "⚡", title: "Moderate Risk of Overlap", detail: "Partial overlap detected across prior art. Emphasize the novel components." },
        { icon: "⭐", title: "Established Open-Source Competition", detail: "'microsoft/graphrag' has significant adoption on GitHub." },
      ],
    },
  },
  concepts: [
    { name: "Query expansion", papers: 0.82, patents: 0.35, code: 0.6 },
    { name: "Knowledge graph", papers: 0.9, patents: 0.55, code: 0.74 },
    { name: "GraphRAG reasoning", papers: 0.58, patents: 0.12, code: 0.41 },
    { name: "Patent prior-art", papers: 0.3, patents: 0.7, code: 0.08 },
    { name: "Blindspot visualization", papers: 0.07, patents: 0.04, code: 0.1 },
  ],
  overlaps: [
    { title: "From Local to Global: A Graph RAG Approach", source: "arxiv", similarity: 0.81, concepts: ["Knowledge graph", "GraphRAG reasoning"] },
    { title: "LLM query rewriting for scholarly search", source: "arxiv", similarity: 0.72, concepts: ["Query expansion"] },
    { title: "Patent novelty search using embeddings", source: "patent", similarity: 0.66, concepts: ["Patent prior-art", "Knowledge graph"] },
    { title: "microsoft/graphrag", source: "github", similarity: 0.62, concepts: ["GraphRAG reasoning", "Knowledge graph"] },
    { title: "langchain-ai/langchain", source: "github", similarity: 0.48, concepts: ["Query expansion"] },
  ],
  gaps: ["Unified overlap scoring across papers + patents + code", "Interactive gap visualization built for students", "Jargon-gap translation before prior-art search"],
})), 3200));
