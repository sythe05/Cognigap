"""Indolance-inspired Local Knowledge Scanner ('The Past')."""

import json
import os
import re
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.core.config import DATA_DIR, DOMAIN_KEYWORD_PATTERNS, settings
from app.core.text_utils import (
    clean_text,
    content_hash,
    extract_top_keywords,
    get_file_timestamp,
    is_binary_file,
    logger,
    truncate_text,
)

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False

SKIP_DIRS = {"node_modules", "__pycache__", ".git", "venv", "env", ".venv", ".env", "dist", "build"}


class LocalScannerService:
    """Scans local files/PDFs/code to build a timestamped local knowledge base."""

    def __init__(self, scan_dirs: List[str] | None = None) -> None:
        self.scan_dirs = scan_dirs or settings.SCAN_DIRECTORIES
        self.compiled_patterns = [re.compile(p, re.IGNORECASE) for p in DOMAIN_KEYWORD_PATTERNS]
        self.knowledge_base: List[Dict[str, Any]] = []
        self._cache_path = DATA_DIR / "local_keywords.json"
        self.load_cache()

    def discover_files(self) -> List[str]:
        discovered: List[str] = []
        for scan_dir in self.scan_dirs:
            if not os.path.isdir(scan_dir):
                continue
            for root, dirs, files in os.walk(scan_dir):
                dirs[:] = [d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS]
                for fname in files:
                    ext = os.path.splitext(fname)[1].lower()
                    if ext in settings.SUPPORTED_EXTENSIONS:
                        discovered.append(os.path.join(root, fname))
        return discovered

    @staticmethod
    def _extract_pdf(filepath: str) -> str:
        if not HAS_PDFPLUMBER:
            return ""
        try:
            chunks = []
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    txt = page.extract_text()
                    if txt:
                        chunks.append(txt)
            return "\n".join(chunks)
        except Exception as exc:
            logger.warning("PDF extraction failed for %s: %s", filepath, exc)
            return ""

    @staticmethod
    def _extract_code(filepath: str) -> str:
        if is_binary_file(filepath):
            return ""
        try:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except OSError:
            return ""

    def scan_all(self, custom_dirs: List[str] | None = None) -> List[Dict[str, Any]]:
        """Scan configured directories, extract keywords, and persist local KB cache."""
        if custom_dirs:
            self.scan_dirs = custom_dirs
        files = self.discover_files()
        entries: List[Dict[str, Any]] = []

        for filepath in files:
            ext = os.path.splitext(filepath)[1].lower()
            text = self._extract_pdf(filepath) if ext == ".pdf" else self._extract_code(filepath)
            if not text or len(text.strip()) < 10:
                continue
            keywords = extract_top_keywords(text, self.compiled_patterns, top_n=18)
            if not keywords:
                continue
            chash = content_hash(text)
            entries.append(
                {
                    "id": f"doc:{chash}",
                    "source_file": filepath,
                    "filename": os.path.basename(filepath),
                    "extension": ext,
                    "timestamp": get_file_timestamp(filepath),
                    "content_hash": chash,
                    "text_length": len(text),
                    "keywords": keywords,
                    "snippet": truncate_text(clean_text(text), 300),
                    "scanned_at": datetime.now().isoformat(),
                }
            )

        self.knowledge_base = entries
        self._save_cache()
        logger.info("Local scanner indexed %d files.", len(entries))
        return entries

    def _save_cache(self) -> None:
        payload = {
            "scan_timestamp": datetime.now().isoformat(),
            "scan_directories": self.scan_dirs,
            "total_files": len(self.knowledge_base),
            "entries": self.knowledge_base,
        }
        self._cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load_cache(self) -> None:
        if self._cache_path.exists():
            try:
                data = json.loads(self._cache_path.read_text(encoding="utf-8"))
                self.knowledge_base = data.get("entries", [])
            except Exception:
                self.knowledge_base = []

    def get_timeline(self) -> List[Dict[str, Any]]:
        timeline = [
            {
                "timestamp": e["timestamp"],
                "file": e["filename"],
                "keywords": [k["keyword"] for k in e.get("keywords", [])[:10]],
            }
            for e in self.knowledge_base
        ]
        timeline.sort(key=lambda x: x["timestamp"])
        return timeline

    def compare_against_local(self, user_text: str) -> Dict[str, Any]:
        """Indolance-style TF-IDF cosine similarity check against local knowledge base."""
        if not self.knowledge_base:
            self.scan_all()
        if not self.knowledge_base:
            return {"score": 100.0, "max_sim": 0.0, "avg_sim": 0.0, "similar_files": [], "file_count": 0}

        docs = [
            f"{' '.join(k['keyword'] for k in e.get('keywords', []))} {e.get('snippet', '')}"
            for e in self.knowledge_base
        ]
        try:
            vec = TfidfVectorizer(max_features=500, stop_words="english", ngram_range=(1, 2), min_df=1)
            mat = vec.fit_transform([user_text] + docs)
            sims = cosine_similarity(mat[0:1], mat[1:]).flatten()
        except ValueError:
            return {"score": 100.0, "max_sim": 0.0, "avg_sim": 0.0, "similar_files": [], "file_count": len(docs)}

        similar_files = []
        for idx, sim in enumerate(sims):
            entry = self.knowledge_base[idx]
            status = (
                "Heavily Overlapping"
                if sim >= settings.LOCAL_SIMILARITY_HIGH
                else "Some Overlap"
                if sim >= settings.LOCAL_SIMILARITY_MEDIUM
                else "Original"
            )
            similar_files.append(
                {
                    "filename": entry["filename"],
                    "similarity": round(float(sim), 4),
                    "status": status,
                    "snippet": entry["snippet"][:180],
                }
            )
        similar_files.sort(key=lambda x: x["similarity"], reverse=True)
        max_sim = float(np.max(sims)) if len(sims) else 0.0
        avg_sim = float(np.mean(sims)) if len(sims) else 0.0
        score = round(max(0.0, min(100.0, (1.0 - avg_sim) * 100.0)), 1)
        return {
            "score": score,
            "max_sim": round(max_sim, 4),
            "avg_sim": round(avg_sim, 4),
            "similar_files": similar_files[:8],
            "file_count": len(docs),
        }
