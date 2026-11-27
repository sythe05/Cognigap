"""Shared text cleaning, keyword extraction, and URL validation helpers."""

import hashlib
import logging
import os
import re
from collections import Counter
from datetime import datetime
from typing import Dict, List


def get_logger(name: str = "cognigap") -> logging.Logger:
    """Create or return a configured logger."""
    log = logging.getLogger(name)
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(name)s — %(levelname)s — %(message)s", "%H:%M:%S")
        )
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    return log


logger = get_logger()

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "it", "as", "be", "this", "that",
    "are", "was", "were", "been", "has", "have", "had", "do", "does",
    "did", "will", "would", "could", "should", "may", "might", "can",
    "shall", "not", "no", "if", "then", "than", "so", "just", "also",
    "more", "most", "such", "when", "where", "which", "who", "whom",
    "how", "what", "why", "all", "each", "every", "both", "few", "many",
    "some", "any", "other", "into", "through", "during", "before",
    "after", "above", "below", "between", "out", "off", "over", "under",
    "again", "further", "once", "here", "there", "about", "up", "very",
    "own", "same", "only", "its", "our", "your", "their", "we", "you",
    "he", "she", "they", "me", "him", "her", "us", "them", "my", "his",
    "being", "having", "doing", "while", "until", "because", "although",
    "using", "based", "approach", "method", "system", "proposed",
    "paper", "results", "study", "research", "analysis", "data",
    "model", "used", "new", "first", "two", "one", "time", "however",
    "since", "well", "even", "still", "need", "get", "make", "like",
    "use", "set", "see", "way", "work", "part", "case", "take",
    "come", "good", "give", "say", "help", "tell", "try", "show",
    "know", "want", "look", "find", "think", "let", "keep", "end",
    "put", "run", "begin", "seem", "call", "turn", "ask", "go",
    "number", "people", "long", "day", "thing", "man", "world", "life",
    "hand", "high", "place", "year", "back", "point", "type", "home",
    "small", "large", "next", "early", "young", "important", "public",
    "must", "right", "left", "old", "big", "great", "different",
    "another", "around", "possible", "available", "particular",
    "second", "last", "certain", "form", "present", "include",
    "provide", "require", "without", "within", "according",
    "among", "across", "along", "already", "rather", "whether",
    "often", "much", "always", "example", "several", "upon", "thus",
    "therefore", "hence", "per", "via", "etc", "app", "project", "idea",
    "checks", "already", "exists", "online", "build", "create",
    "def", "return", "import", "class", "self", "none", "true", "false",
    "print", "else", "elif", "pass", "break", "continue", "lambda",
    "try", "except", "finally", "raise", "assert", "yield", "global",
    "del", "exec", "eval", "file", "open", "read", "write", "close",
    "line", "function", "variable", "value", "string", "list", "dict",
    "int", "float", "bool", "str", "len", "range", "enumerate",
}


def clean_text(text: str) -> str:
    """Strip URLs, emails, and special symbols while keeping technical slashes/hyphens."""
    if not text:
        return ""
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s/\-\.]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_words(text: str, min_length: int = 3) -> List[str]:
    """Extract meaningful lowercase tokens after stopword removal."""
    cleaned = clean_text(text)
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", cleaned.lower())
    return [w for w in tokens if w not in STOPWORDS and len(w) >= min_length]


def extract_top_keywords(text: str, compiled_patterns: List[re.Pattern], top_n: int = 18) -> List[Dict]:
    """Extract domain-pattern keywords followed by top-frequency tokens."""
    found = []
    seen = set()
    for pat in compiled_patterns:
        matches = pat.findall(text or "")
        if matches:
            kw = re.sub(r"\s+", " ", matches[0].strip())
            low = kw.lower()
            if low not in seen:
                seen.add(low)
                found.append({"keyword": kw, "count": len(matches), "type": "domain"})

    counts = Counter(extract_words(text))
    for word, cnt in counts.most_common(top_n):
        if word not in seen:
            seen.add(word)
            found.append({"keyword": word, "count": cnt, "type": "frequency"})
    return found


def validate_url(url: str) -> str:
    """Normalize and validate an external HTTP/DOI URL."""
    if not url or not isinstance(url, str):
        return ""
    url = url.strip()
    if url.startswith("http://") or url.startswith("https://"):
        return url
    if url.startswith("//"):
        return "https:" + url
    if "doi.org" in url or url.startswith("10."):
        doi = url.replace("https://doi.org/", "").replace("http://doi.org/", "")
        return f"https://doi.org/{doi}"
    return ""


def truncate_text(text: str, max_length: int = 240) -> str:
    """Truncate text cleanly with ellipsis."""
    if not text or len(text) <= max_length:
        return text or ""
    return text[: max_length - 3] + "..."


def content_hash(text: str) -> str:
    """Compute short SHA-256 digest of document text."""
    return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()[:16]


def get_file_timestamp(filepath: str) -> str:
    """Return file mtime in ISO format."""
    try:
        return datetime.fromtimestamp(os.path.getmtime(filepath)).isoformat()
    except OSError:
        return datetime.now().isoformat()


def is_binary_file(filepath: str) -> bool:
    """Check if a file contains null bytes."""
    try:
        with open(filepath, "rb") as f:
            return b"\x00" in f.read(1024)
    except OSError:
        return True
