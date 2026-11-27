"""CogniGap FastAPI Application — Unified GraphRAG, Neo4j Desktop, Qdrant & Indolance Concepts."""

from contextlib import asynccontextmanager
import json
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import DATA_DIR, settings
from app.core.text_utils import logger
from app.db.neo4j_client import Neo4jKnowledgeGraph
from app.schemas import AnalyzeRequest, AnalyzeResponse, LocalScanRequest
from app.services.graphrag_engine import GraphRAGEngine
from app.services.local_scanner import LocalScannerService
from app.services.query_expander import QueryExpanderService
from app.services.source_fetcher import SourceFetcherService
from app.services.vector_store import VectorStoreService

kg = Neo4jKnowledgeGraph()
vectors = VectorStoreService()
local_scanner = LocalScannerService()
expander = QueryExpanderService()
fetcher = SourceFetcherService()
engine = GraphRAGEngine(
    kg=kg,
    vectors=vectors,
    local_scanner=local_scanner,
    expander=expander,
    fetcher=fetcher,
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Index local knowledge base into Neo4j & Qdrant on startup."""
    try:
        summary = await engine.index_local_kb()
        logger.info("Startup local KB indexing complete: %s", summary)
    except Exception as exc:
        logger.warning("Startup local KB indexing skipped: %s", exc)
    yield
    kg.close()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AI-Powered Project Novelty and Overlap Detection Engine (GraphRAG + Neo4j Desktop + Qdrant)",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    """System health check reporting Neo4j Desktop, Qdrant, LLM, and local KB status."""
    return {
        "status": "ok",
        "neo4j_connected": kg.connected,
        "neo4j_uri": settings.NEO4J_URI,
        "llm_provider": expander.active_provider(),
        "qdrant": vectors.stats(),
        "local_files_indexed": len(local_scanner.knowledge_base),
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze_idea(payload: AnalyzeRequest) -> Dict[str, Any]:
    """
    Primary CogniGap endpoint expected by cognigap-frontend (lib/api.js -> POST /analyze).
    Executes all 7 stages: Query Expansion -> Multi-Domain Fetch -> Qdrant + Neo4j -> GraphRAG -> Blindspot Matrix.
    """
    idea = payload.idea.strip()
    if len(idea) < 5:
        raise HTTPException(status_code=400, detail="Idea description must be at least 5 characters.")
    return await engine.analyze(idea)


@app.post("/api/local/scan")
async def scan_local_files(payload: LocalScanRequest | None = None) -> Dict[str, Any]:
    """Indolance Local Reader: scan local files/PDFs/code into Neo4j & Qdrant."""
    if payload and payload.directories:
        local_scanner.scan_dirs = payload.directories
    summary = await engine.index_local_kb()
    return {
        "success": True,
        **summary,
        "timeline": local_scanner.get_timeline(),
    }


@app.get("/api/local/timeline")
def get_local_timeline() -> Dict[str, Any]:
    """Return timestamped keyword evolution from Indolance Local Reader."""
    return {
        "success": True,
        "total_files": len(local_scanner.knowledge_base),
        "timeline": local_scanner.get_timeline(),
    }


@app.get("/api/graph")
def get_graph_snapshot() -> Dict[str, Any]:
    """Inspect Neo4j Desktop (or fallback) Knowledge Graph node and relationship counts."""
    return kg.get_snapshot()


@app.post("/api/neo4j/reconnect")
def reconnect_neo4j() -> Dict[str, Any]:
    """Reconnect to Neo4j Desktop after starting your local DBMS."""
    ok = kg.reconnect()
    return {"neo4j_connected": ok, "uri": settings.NEO4J_URI, "database": settings.NEO4J_DATABASE}


@app.get("/api/results")
def get_last_results() -> Dict[str, Any]:
    """Return the latest persisted analysis report."""
    path = DATA_DIR / "analysis_results.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No analysis results recorded yet.")
    return json.loads(path.read_text(encoding="utf-8"))
