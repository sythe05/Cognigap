"""Neo4j Desktop Knowledge Graph client with multi-hop GraphRAG reasoning and graceful fallback."""

from collections import Counter, defaultdict
import hashlib
from typing import Any, Dict, List, Optional, Tuple

from neo4j import GraphDatabase

from app.core.config import settings
from app.core.text_utils import logger

SOURCE_TO_LABEL = {
    "arxiv": "ResearchPaper",
    "patent": "Patent",
    "github": "Repository",
}

SOURCE_TO_BUCKET = {
    "arxiv": "papers",
    "patent": "patents",
    "github": "code",
}


class Neo4jKnowledgeGraph:
    """Manages Neo4j Desktop persistence and multi-hop GraphRAG traversal."""

    def __init__(self) -> None:
        self.driver = None
        self.connected = False
        # In-memory mirror so GraphRAG still works if Neo4j Desktop is temporarily paused
        self._works: Dict[str, Dict[str, Any]] = {}
        self._work_concepts: Dict[str, set] = defaultdict(set)
        self._concept_works: Dict[str, set] = defaultdict(set)
        self._co_occurs: Dict[str, Counter] = defaultdict(Counter)
        self._documents: Dict[str, Dict[str, Any]] = {}
        self._doc_concepts: Dict[str, set] = defaultdict(set)
        self._ideas: Dict[str, Dict[str, Any]] = {}
        self._connect()

    def _connect(self) -> None:
        """Attempt connection to Neo4j Desktop; degrade gracefully if paused."""
        if not settings.NEO4J_URI or not settings.NEO4J_USERNAME or not settings.NEO4J_PASSWORD:
            logger.warning("Neo4j credentials incomplete; running with in-memory graph mirror.")
            return
        try:
            drv = GraphDatabase.driver(
                settings.NEO4J_URI,
                auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD),
                connection_timeout=3.0,
            )
            drv.verify_connectivity()
            self.driver = drv
            self.connected = True
            self.create_constraints()
            logger.info("Connected to Neo4j Desktop at %s (db=%s)", settings.NEO4J_URI, settings.NEO4J_DATABASE)
        except Exception as exc:
            logger.warning("Neo4j Desktop unreachable (%s); using in-memory graph mirror.", exc)
            self.driver = None
            self.connected = False

    def reconnect(self) -> bool:
        """Retry connecting to Neo4j Desktop."""
        if self.driver:
            try:
                self.driver.close()
            except Exception:
                pass
        self.driver = None
        self.connected = False
        self._connect()
        return self.connected

    def close(self) -> None:
        """Close Neo4j driver cleanly."""
        if self.driver:
            try:
                self.driver.close()
            except Exception:
                pass
            self.driver = None
            self.connected = False

    def _run_cypher(self, query: str, params: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Execute a Cypher statement safely; fall back if Neo4j stops mid-run."""
        if not self.connected or not self.driver:
            return []
        try:
            with self.driver.session(database=settings.NEO4J_DATABASE) as session:
                result = session.run(query, params or {})
                return [record.data() for record in result]
        except Exception as exc:
            logger.warning("Neo4j query failed (%s); falling back to in-memory graph.", exc)
            self.connected = False
            return []

    def create_constraints(self) -> None:
        """Ensure uniqueness constraints exist for all Knowledge Graph entity types."""
        constraints = [
            "CREATE CONSTRAINT doc_id IF NOT EXISTS FOR (n:Document) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT concept_name IF NOT EXISTS FOR (n:Concept) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (n:ResearchPaper) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT patent_id IF NOT EXISTS FOR (n:Patent) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT repo_id IF NOT EXISTS FOR (n:Repository) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT idea_id IF NOT EXISTS FOR (n:ProjectIdea) REQUIRE n.id IS UNIQUE",
        ]
        for cypher in constraints:
            self._run_cypher(cypher)

    @staticmethod
    def _norm_concept(name: str) -> str:
        return " ".join((name or "").strip().lower().split())

    def save_document(self, doc: Dict[str, Any], concepts: List[str]) -> str:
        """Store a scanned local document and link its extracted concepts."""
        doc_id = doc["id"]
        norm_concepts = [self._norm_concept(c) for c in concepts if self._norm_concept(c)]
        self._documents[doc_id] = doc
        self._doc_concepts[doc_id] = set(norm_concepts)
        self._update_co_occurrence(norm_concepts)

        if self.connected:
            self._run_cypher(
                """
                MERGE (d:Document {id: $id})
                SET d.filename = $filename,
                    d.path = $path,
                    d.content_hash = $content_hash,
                    d.timestamp = $timestamp,
                    d.snippet = $snippet
                WITH d
                UNWIND $concepts AS cname
                MERGE (c:Concept {name: cname})
                MERGE (d)-[:CONTAINS_CONCEPT]->(c)
                """,
                {
                    "id": doc_id,
                    "filename": doc.get("filename", ""),
                    "path": doc.get("source_file", ""),
                    "content_hash": doc.get("content_hash", ""),
                    "timestamp": doc.get("timestamp", ""),
                    "snippet": doc.get("snippet", ""),
                    "concepts": norm_concepts,
                },
            )
            self._persist_co_occurrence(norm_concepts)
        return doc_id

    def save_work(self, work: Dict[str, Any], concepts: List[str]) -> str:
        """Store a paper, patent, or GitHub repo node and link its concepts."""
        work_id = work["id"]
        source = work.get("source", "arxiv")
        label = SOURCE_TO_LABEL.get(source, "ResearchPaper")
        norm_concepts = [self._norm_concept(c) for c in concepts if self._norm_concept(c)]

        self._works[work_id] = work
        for cname in norm_concepts:
            self._work_concepts[work_id].add(cname)
            self._concept_works[cname].add(work_id)
        self._update_co_occurrence(norm_concepts)

        if self.connected:
            self._run_cypher(
                f"""
                MERGE (w:{label} {{id: $id}})
                SET w.title = $title,
                    w.url = $url,
                    w.snippet = $snippet,
                    w.source = $source,
                    w.raw_source = $raw_source,
                    w.year = $year,
                    w.citations = $citations,
                    w.stars = $stars
                WITH w
                UNWIND $concepts AS cname
                MERGE (c:Concept {{name: cname}})
                MERGE (w)-[:COVERS_CONCEPT]->(c)
                """,
                {
                    "id": work_id,
                    "title": work.get("title", ""),
                    "url": work.get("url", ""),
                    "snippet": work.get("snippet", ""),
                    "source": source,
                    "raw_source": work.get("raw_source", source),
                    "year": work.get("year"),
                    "citations": int(work.get("citations") or 0),
                    "stars": int(work.get("stars") or 0),
                    "concepts": norm_concepts,
                },
            )
            self._persist_co_occurrence(norm_concepts)
        return work_id

    def save_idea(self, idea_text: str, queries: List[str], concepts: List[str], originality: float) -> str:
        """Persist the submitted project idea, expanded queries, and proposed concepts."""
        idea_id = "idea:" + hashlib.sha256(idea_text.strip().lower().encode("utf-8")).hexdigest()[:12]
        norm_concepts = [self._norm_concept(c) for c in concepts if self._norm_concept(c)]
        self._ideas[idea_id] = {
            "id": idea_id,
            "text": idea_text,
            "queries": queries,
            "concepts": norm_concepts,
            "originality": originality,
        }
        if self.connected:
            self._run_cypher(
                """
                MERGE (i:ProjectIdea {id: $id})
                SET i.text = $text,
                    i.expanded_queries = $queries,
                    i.originality_score = $originality
                WITH i
                UNWIND $concepts AS cname
                MERGE (c:Concept {name: cname})
                MERGE (i)-[:PROPOSES_CONCEPT]->(c)
                """,
                {
                    "id": idea_id,
                    "text": idea_text,
                    "queries": queries,
                    "originality": float(originality),
                    "concepts": norm_concepts,
                },
            )
        return idea_id

    def link_idea_overlap(self, idea_id: str, work: Dict[str, Any], similarity: float) -> None:
        """Create an OVERLAPS_WITH relationship from the project idea to an existing work."""
        if not self.connected:
            return
        label = SOURCE_TO_LABEL.get(work.get("source", "arxiv"), "ResearchPaper")
        self._run_cypher(
            f"""
            MATCH (i:ProjectIdea {{id: $idea_id}})
            MATCH (w:{label} {{id: $work_id}})
            MERGE (i)-[r:OVERLAPS_WITH]->(w)
            SET r.similarity = $similarity
            """,
            {"idea_id": idea_id, "work_id": work["id"], "similarity": float(similarity)},
        )

    def _update_co_occurrence(self, concepts: List[str]) -> None:
        unique = sorted(set(concepts))[:12]
        for i, c1 in enumerate(unique):
            for c2 in unique[i + 1 :]:
                self._co_occurs[c1][c2] += 1
                self._co_occurs[c2][c1] += 1

    def _persist_co_occurrence(self, concepts: List[str]) -> None:
        unique = sorted(set(concepts))[:10]
        pairs = [{"a": unique[i], "b": unique[j]} for i in range(len(unique)) for j in range(i + 1, len(unique))]
        if not pairs:
            return
        self._run_cypher(
            """
            UNWIND $pairs AS pair
            MATCH (a:Concept {name: pair.a}), (b:Concept {name: pair.b})
            MERGE (a)-[r:CO_OCCURS_WITH]-(b)
            SET r.weight = coalesce(r.weight, 0) + 1
            """,
            {"pairs": pairs},
        )

    def multihop_reasoning(self, seed_concepts: List[str], candidate_work_ids: List[str]) -> Dict[str, Any]:
        """
        Perform 1-hop and 2-hop graph reasoning over concepts and prior works.
        Returns per-work hop bonus, matched concepts, and 2-hop gap concepts.
        """
        norm_seeds = [self._norm_concept(c) for c in seed_concepts if self._norm_concept(c)]
        seed_set = set(norm_seeds)
        candidate_set = set(candidate_work_ids)

        hop_scores: Dict[str, float] = defaultdict(float)
        work_matched_concepts: Dict[str, List[str]] = defaultdict(list)
        two_hop_gap_counts: Counter = Counter()

        # Try Neo4j Cypher multi-hop query first when live
        if self.connected and norm_seeds:
            rows = self._run_cypher(
                """
                MATCH (c:Concept) WHERE c.name IN $seeds
                OPTIONAL MATCH (w)-[:COVERS_CONCEPT]->(c)
                WHERE w.id IN $candidates
                WITH c, collect(DISTINCT {id: w.id, hop: 1, concept: c.name}) AS direct_hits
                OPTIONAL MATCH (c)-[:CO_OCCURS_WITH]-(c2:Concept)<-[:COVERS_CONCEPT]-(w2)
                WHERE w2.id IN $candidates AND NOT c2.name IN $seeds
                RETURN c.name AS seed,
                       direct_hits,
                       collect(DISTINCT {id: w2.id, hop: 2, concept: c2.name}) AS two_hop_hits
                """,
                {"seeds": norm_seeds, "candidates": list(candidate_set)},
            )
            if rows:
                for row in rows:
                    for hit in row.get("direct_hits") or []:
                        wid = hit.get("id")
                        if wid:
                            hop_scores[wid] += 1.0
                            if hit.get("concept") not in work_matched_concepts[wid]:
                                work_matched_concepts[wid].append(hit["concept"])
                    for hit in row.get("two_hop_hits") or []:
                        wid = hit.get("id")
                        cname = hit.get("concept")
                        if wid:
                            hop_scores[wid] += 0.45
                        if cname and cname not in seed_set:
                            two_hop_gap_counts[cname] += 1
                return {
                    "hop_scores": dict(hop_scores),
                    "work_matched_concepts": dict(work_matched_concepts),
                    "gap_concepts": [c for c, _ in two_hop_gap_counts.most_common(10)],
                }

        # In-memory multi-hop fallback (exact same 1-hop & 2-hop semantics)
        for seed in norm_seeds:
            for wid in self._concept_works.get(seed, set()):
                if wid in candidate_set:
                    hop_scores[wid] += 1.0
                    if seed not in work_matched_concepts[wid]:
                        work_matched_concepts[wid].append(seed)
            for neighbor, weight in self._co_occurs.get(seed, {}).most_common(8):
                if neighbor not in seed_set:
                    two_hop_gap_counts[neighbor] += weight
                    for wid in self._concept_works.get(neighbor, set()):
                        if wid in candidate_set:
                            hop_scores[wid] += 0.40

        return {
            "hop_scores": dict(hop_scores),
            "work_matched_concepts": dict(work_matched_concepts),
            "gap_concepts": [c for c, _ in two_hop_gap_counts.most_common(10)],
        }

    def get_snapshot(self) -> Dict[str, Any]:
        """Return Knowledge Graph node/edge counts for diagnostics."""
        if self.connected:
            counts = self._run_cypher(
                """
                MATCH (n)
                RETURN labels(n)[0] AS label, count(n) AS count
                """
            )
            edges = self._run_cypher("MATCH ()-[r]->() RETURN type(r) AS rel, count(r) AS count")
            return {
                "neo4j_connected": True,
                "uri": settings.NEO4J_URI,
                "database": settings.NEO4J_DATABASE,
                "nodes": {r["label"]: r["count"] for r in counts if r.get("label")},
                "relationships": {r["rel"]: r["count"] for r in edges if r.get("rel")},
            }
        return {
            "neo4j_connected": False,
            "uri": settings.NEO4J_URI,
            "database": settings.NEO4J_DATABASE,
            "nodes": {
                "ResearchPaper": sum(1 for w in self._works.values() if w.get("source") == "arxiv"),
                "Patent": sum(1 for w in self._works.values() if w.get("source") == "patent"),
                "Repository": sum(1 for w in self._works.values() if w.get("source") == "github"),
                "Document": len(self._documents),
                "Concept": len(self._concept_works),
                "ProjectIdea": len(self._ideas),
            },
            "relationships": {
                "COVERS_CONCEPT": sum(len(v) for v in self._work_concepts.values()),
                "CO_OCCURS_WITH": sum(len(v) for v in self._co_occurs.values()) // 2,
            },
        }
