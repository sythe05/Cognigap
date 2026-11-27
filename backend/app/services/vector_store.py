"""Embedded Qdrant Vector Store and dense semantic embedding service."""

import hashlib
import math
import re
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.core.config import settings
from app.core.text_utils import extract_words, logger

WORKS_COLLECTION = "cognigap_works"
LOCAL_COLLECTION = "cognigap_local"

# Lightweight semantic synonym groups so offline embeddings align informal & formal vocabulary
SEMANTIC_GROUPS = [
    {"idea", "proposal", "concept", "project", "capstone", "prototype"},
    {"novelty", "originality", "plagiarism", "overlap", "duplicate", "unique", "uncharted"},
    {"search", "retrieval", "lookup", "discovery", "matching", "query"},
    {"graph", "knowledge", "ontology", "entity", "relationship", "subgraph", "multihop"},
    {"paper", "academic", "research", "publication", "arxiv", "citation", "literature"},
    {"patent", "prior-art", "filing", "claim", "invention", "intellectual"},
    {"code", "repository", "github", "open-source", "implementation", "library"},
    {"chatbot", "assistant", "qa", "dialogue", "conversational", "rag", "llm"},
    {"pdf", "document", "notes", "markdown", "file", "text"},
    {"drone", "uav", "aerial", "camera", "imagery", "vision"},
    {"crop", "plant", "leaf", "agriculture", "disease", "blight", "farmer", "pesticide", "spray"},
    {"iot", "sensor", "esp32", "raspberry", "mqtt", "edge", "embedded"},
    {"security", "encryption", "aes", "rsa", "intrusion", "zero-trust", "pcap", "atecc608a"},
]
SYNONYM_MAP: Dict[str, int] = {}
for idx, grp in enumerate(SEMANTIC_GROUPS):
    for tok in grp:
        SYNONYM_MAP[tok] = idx


class VectorStoreService:
    """Manages embedded local Qdrant collections and dense embeddings."""

    def __init__(self) -> None:
        self.dim = settings.VECTOR_DIM
        self.mode = "local-disk"
        try:
            self.client = QdrantClient(path=settings.QDRANT_PATH)
        except Exception as exc:
            logger.warning("Qdrant disk path unavailable (%s); using in-memory Qdrant.", exc)
            self.client = QdrantClient(":memory:")
            self.mode = "in-memory"
        self._ensure_collections()

    def _ensure_collections(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        for name in (WORKS_COLLECTION, LOCAL_COLLECTION):
            if name not in existing:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
                )

    @staticmethod
    def _point_id(raw_id: str) -> int:
        return int(hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:15], 16)

    def _fit_dim(self, vec: List[float]) -> List[float]:
        arr = np.asarray(vec, dtype=np.float32)
        if arr.shape[0] > self.dim:
            arr = arr[: self.dim]
        elif arr.shape[0] < self.dim:
            arr = np.pad(arr, (0, self.dim - arr.shape[0]))
        norm = float(np.linalg.norm(arr))
        if norm > 0:
            arr = arr / norm
        return arr.tolist()

    def _local_semantic_embedding(self, text: str) -> List[float]:
        """Deterministic 384-d L2-normalized semantic projection (unigrams + bigrams + synonym clusters)."""
        vec = np.zeros(self.dim, dtype=np.float32)
        words = extract_words(text, min_length=2)
        if not words:
            words = re.findall(r"[a-z0-9]+", (text or "").lower())
        features: List[tuple] = []
        for w in words:
            features.append((f"u:{w}", 1.0))
            if w in SYNONYM_MAP:
                features.append((f"syn:{SYNONYM_MAP[w]}", 1.8))
        for i in range(len(words) - 1):
            features.append((f"b:{words[i]}_{words[i + 1]}", 1.4))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec.tolist()

    async def embed_text(self, text: str) -> List[float]:
        """Embed text using Gemini/OpenAI embeddings if configured, else deterministic semantic projection."""
        if settings.GEMINI_API_KEY:
            try:
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"text-embedding-004:embedContent?key={settings.GEMINI_API_KEY}"
                )
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        url,
                        json={"content": {"parts": [{"text": text[:4000]}]}},
                    )
                    if resp.status_code == 200:
                        values = resp.json().get("embedding", {}).get("values")
                        if values:
                            return self._fit_dim(values)
            except Exception as exc:
                logger.debug("Gemini embedding fallback triggered: %s", exc)

        if settings.OPENAI_API_KEY:
            try:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    resp = await client.post(
                        "https://api.openai.com/v1/embeddings",
                        headers={"Authorization": f"Bearer {settings.OPENAI_API_KEY}"},
                        json={"model": "text-embedding-3-small", "input": text[:4000]},
                    )
                    if resp.status_code == 200:
                        values = resp.json()["data"][0]["embedding"]
                        return self._fit_dim(values)
            except Exception as exc:
                logger.debug("OpenAI embedding fallback triggered: %s", exc)

        return self._local_semantic_embedding(text)

    async def upsert_works(self, works: List[Dict[str, Any]]) -> int:
        """Embed and upsert retrieved works into Qdrant."""
        if not works:
            return 0
        points: List[PointStruct] = []
        for work in works:
            body = f"{work.get('title', '')} {work.get('snippet', '')} {' '.join(work.get('keywords', []))}"
            vec = await self.embed_text(body)
            points.append(
                PointStruct(
                    id=self._point_id(work["id"]),
                    vector=vec,
                    payload={
                        "work_id": work["id"],
                        "title": work.get("title", ""),
                        "source": work.get("source", "arxiv"),
                        "url": work.get("url", ""),
                        "year": work.get("year"),
                        "keywords": work.get("keywords", []),
                    },
                )
            )
        self.client.upsert(collection_name=WORKS_COLLECTION, points=points)
        return len(points)

    async def upsert_local_docs(self, docs: List[Dict[str, Any]]) -> int:
        """Embed and upsert local documents into Qdrant."""
        if not docs:
            return 0
        points: List[PointStruct] = []
        for doc in docs:
            kw_str = " ".join(k["keyword"] for k in doc.get("keywords", []))
            vec = await self.embed_text(f"{doc.get('filename', '')} {kw_str} {doc.get('snippet', '')}")
            points.append(
                PointStruct(
                    id=self._point_id(doc["id"]),
                    vector=vec,
                    payload={
                        "doc_id": doc["id"],
                        "filename": doc.get("filename", ""),
                        "path": doc.get("source_file", ""),
                        "snippet": doc.get("snippet", ""),
                    },
                )
            )
        self.client.upsert(collection_name=LOCAL_COLLECTION, points=points)
        return len(points)

    async def search_similar(self, query_text: str, collection: str = WORKS_COLLECTION, limit: int = 30) -> Dict[str, float]:
        """Return {item_id: cosine_similarity_0_to_1} from Qdrant."""
        vec = await self.embed_text(query_text)
        try:
            res = self.client.query_points(collection_name=collection, query=vec, limit=limit)
            hits = res.points
        except AttributeError:
            hits = self.client.search(collection_name=collection, query_vector=vec, limit=limit)

        scores: Dict[str, float] = {}
        key_field = "work_id" if collection == WORKS_COLLECTION else "doc_id"
        for hit in hits:
            payload = hit.payload or {}
            item_id = payload.get(key_field)
            if item_id:
                scores[item_id] = max(0.0, min(1.0, float(hit.score)))
        return scores

    def stats(self) -> Dict[str, Any]:
        """Return Qdrant collection counts."""
        works_count = self.client.count(WORKS_COLLECTION).count
        local_count = self.client.count(LOCAL_COLLECTION).count
        return {
            "mode": self.mode,
            "path": settings.QDRANT_PATH if self.mode == "local-disk" else ":memory:",
            "works_vectors": works_count,
            "local_vectors": local_count,
        }
