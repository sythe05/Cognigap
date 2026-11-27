"""End-to-end verification tests for CogniGap backend & frontend API contract."""

import asyncio
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app, engine


MOCK_WORKS = [
    {
        "id": "arxiv:test1",
        "title": "From Local to Global: A Graph RAG Approach to Query-Focused Summarization",
        "snippet": "Knowledge graph retrieval-augmented generation and multi-hop reasoning over entity subgraphs.",
        "url": "https://arxiv.org/abs/2404.16130",
        "year": 2024,
        "citations": 320,
        "stars": 0,
        "source": "arxiv",
        "raw_source": "arxiv",
        "query": "graph retrieval-augmented generation",
        "keywords": ["knowledge graph", "graphrag", "multi-hop reasoning", "rag"],
    },
    {
        "id": "patent:test1",
        "title": "Method for Automated Prior-Art Novelty Detection Using Knowledge Graphs",
        "snippet": "Patent filing describing semantic query expansion and prior-art overlap scoring.",
        "url": "https://patents.google.com/patent/US20240001234A1/en",
        "year": 2024,
        "citations": 0,
        "stars": 0,
        "source": "patent",
        "raw_source": "google_patents",
        "query": "prior-art novelty detection",
        "keywords": ["prior-art", "query expansion", "knowledge graph", "novelty"],
    },
    {
        "id": "github:test1",
        "title": "microsoft/graphrag",
        "snippet": "A modular graph-based Retrieval-Augmented Generation (RAG) system using Neo4j and LLMs.",
        "url": "https://github.com/microsoft/graphrag",
        "year": 2024,
        "citations": 0,
        "stars": 21000,
        "source": "github",
        "raw_source": "github",
        "query": "graphrag knowledge graph",
        "keywords": ["graphrag", "knowledge graph", "llm", "neo4j"],
    },
]


def test_health_and_local_scan():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert "qdrant" in body

        scan_res = client.post("/api/local/scan", json={})
        assert scan_res.status_code == 200
        assert scan_res.json()["scanned_files"] >= 2

        tl_res = client.get("/api/local/timeline")
        assert tl_res.status_code == 200
        assert tl_res.json()["total_files"] >= 2


def test_analyze_frontend_contract():
    with patch.object(engine.fetcher, "fetch_all", new=AsyncMock(return_value=MOCK_WORKS)):
        with TestClient(app) as client:
            res = client.post(
                "/analyze",
                json={"idea": "An app that checks if my project idea already exists online using knowledge graphs"},
            )
            assert res.status_code == 200
            data = res.json()

            # Exact contract required by frontend/lib/api.js
            assert isinstance(data["expanded_queries"], list) and len(data["expanded_queries"]) >= 3
            assert 0 <= data["originality_score"] <= 100
            assert len(data["concepts"]) >= 4
            for c in data["concepts"]:
                assert set(c.keys()) == {"name", "papers", "patents", "code"}
                assert 0.0 <= c["papers"] <= 1.0
                assert 0.0 <= c["patents"] <= 1.0
                assert 0.0 <= c["code"] <= 1.0

            assert len(data["overlaps"]) == 3
            for o in data["overlaps"]:
                assert o["source"] in {"arxiv", "patent", "github"}
                assert 0.0 <= o["similarity"] <= 1.0
                assert o["url"].startswith("https://")

            assert len(data["gaps"]) >= 1
            b = data["baselines"]
            assert b["cognigap"] >= b["naive_rag"] >= b["keyword"]

            graph = client.get("/api/graph").json()
            assert graph["nodes"]["Concept"] >= 4
            assert graph["nodes"]["ProjectIdea"] >= 1

            insights = data["details"]["insights"]
            assert isinstance(insights["pros"], list)
            assert isinstance(insights["cons"], list)
            assert "recommendation" in insights and "recommendation_detail" in insights
            assert data["details"]["local_file_count"] >= 2
