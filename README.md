# CogniGap — AI-Powered Project Novelty & Overlap Detection Engine

CogniGap bridges the **jargon gap** between everyday student project descriptions and formal academic papers, patent filings, and open-source repositories. It combines **Project Indolance's core intelligence concepts** (Local Knowledge Scanner, Multi-Source Global Search, Dual Originality & Gap Analysis) with **CogniGap's GraphRAG architecture** (**FastAPI**, **Neo4j Desktop**, **embedded Qdrant**, **LLM Query Expansion**, and the **Next.js Blindspot Matrix** frontend).

## Architecture (7-Stage Pipeline)

1. **Informal Idea & Local Knowledge Base ("The Past")** — Accepts plain-English proposals and scans local files (`.pdf`, `.py`, `.md`, `.tex`, etc.) via `LocalScannerService` into Neo4j & Qdrant.
2. **LLM Query Expansion Engine** — Auto-detects `GEMINI_API_KEY`, `OPENAI_API_KEY`, or `GROQ_API_KEY` (with a built-in local technical ontology fallback when offline/unset) to translate casual wording into formal academic/patent queries and core concepts.
3. **Multi-Domain Data Sources ("The Present")** — Concurrently queries **ArXiv**, **Semantic Scholar**, **OpenAlex**, **PQAI / Google Patents**, and **GitHub Search** (including README deep search).
4. **Vector Storage (Embedded Qdrant)** — Embeds retrieved works and local documents into local disk-backed Qdrant (`backend/data/qdrant_db`).
5. **Knowledge Graph (Neo4j Desktop)** — Stores `:ProjectIdea`, `:Concept`, `:ResearchPaper`, `:Patent`, `:Repository`, and `:Document` nodes plus `[:COVERS_CONCEPT]`, `[:CO_OCCURS_WITH]`, and `[:OVERLAPS_WITH]` edges (with an automatic in-memory graph mirror if Neo4j Desktop is temporarily paused).
6. **GraphRAG Processing Engine ("The Future")** — Performs 1-hop and 2-hop graph reasoning combined with Qdrant vector similarity and TF-IDF cosine similarity to build the **Blindspot Matrix**, calculate originality, identify structural gaps, and benchmark **Keyword vs. Naive RAG vs. CogniGap GraphRAG**.
7. **CogniGap Web Dashboard** — Unmodified Next.js frontend (`frontend/`) visualizing the originality ring, Blindspot Matrix heatmap, interactive overlap graph, sources filter, and benchmark comparison.

---

## Project Structure

```text
Cognigap-Final/
├── backend/
│   ├── app/
│   │   ├── core/          # Settings, domain patterns, text & keyword utilities
│   │   ├── db/            # Neo4j Desktop GraphDB client + multi-hop Cypher
│   │   ├── services/      # LocalScanner, QueryExpander, SourceFetcher, VectorStore, GraphRAG
│   │   ├── schemas.py     # Pydantic models matching frontend/lib/api.js
│   │   └── main.py        # FastAPI routes (/analyze, /health, /api/local/scan, /api/graph)
│   ├── sample_files/      # Sample local research notes & code for Local KB scanning
│   ├── tests/             # Pipeline & API contract tests
│   ├── .env.example
│   └── requirements.txt
└── frontend/              # CogniGap Next.js frontend (as-is)
    ├── app/
    ├── lib/api.js
    ├── .env.local         # NEXT_PUBLIC_API_URL=http://localhost:8000
    └── package.json
```

---

## Setup & Running

### 1. Start Neo4j Desktop
1. Open **Neo4j Desktop** and start your local DBMS (default Bolt URI: `bolt://localhost:7687`, database: `neo4j`).
2. Update `backend/.env` with your Neo4j Desktop credentials (and optionally `GEMINI_API_KEY`, `OPENAI_API_KEY`, `GROQ_API_KEY`, `GITHUB_TOKEN`, or `PQAI_API_KEY`):
   ```env
   NEO4J_URI=bolt://localhost:7687
   NEO4J_USERNAME=neo4j
   NEO4J_PASSWORD=your_password
   NEO4J_DATABASE=neo4j
   ```

### 2. Start the FastAPI Backend (`http://localhost:8000`)
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
- Verify health & Neo4j Desktop connection: `GET http://localhost:8000/health`
- If you start Neo4j Desktop after the backend is already running, trigger `POST http://localhost:8000/api/neo4j/reconnect`.

### 3. Start the CogniGap Frontend (`http://localhost:3000`)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000` in your browser.
