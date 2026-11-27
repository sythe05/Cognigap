"""Centralized settings and domain configuration for CogniGap."""

import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
SAMPLE_DIR = BASE_DIR / "sample_files"
DATA_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)


def _parse_scan_dirs() -> List[str]:
    raw = os.getenv("LOCAL_SCAN_DIRS", "").strip()
    if not raw:
        return [str(SAMPLE_DIR)]
    dirs = [d.strip() for d in raw.split(",") if d.strip()]
    return dirs or [str(SAMPLE_DIR)]


class Settings:
    """Application settings loaded from environment variables."""

    APP_NAME: str = "CogniGap GraphRAG Engine"
    APP_VERSION: str = "1.0.0"

    # Server
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))

    # Neo4j Desktop
    NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USERNAME: str = os.getenv("NEO4J_USERNAME", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "password")
    NEO4J_DATABASE: str = os.getenv("NEO4J_DATABASE", "neo4j")

    # Qdrant embedded vector DB
    QDRANT_PATH: str = str((BASE_DIR / os.getenv("QDRANT_PATH", "data/qdrant_db")).resolve())
    VECTOR_DIM: int = 384

    # LLM providers (optional, auto-detected)
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "").strip()
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip()

    # External APIs
    GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "").strip()
    PQAI_API_KEY: str = os.getenv("PQAI_API_KEY", "").strip()
    USER_AGENT: str = "CogniGap/1.0 (Capstone Group 24; Academic Research & Prior-Art Engine)"

    # Local knowledge scanner
    SCAN_DIRECTORIES: List[str] = _parse_scan_dirs()
    SUPPORTED_EXTENSIONS = {
        ".pdf", ".py", ".c", ".cpp", ".h", ".tex", ".md", ".txt", ".java", ".js", ".ts", ".rs"
    }

    # Similarity & originality thresholds (adapted from Indolance)
    LOCAL_SIMILARITY_HIGH: float = 0.60
    LOCAL_SIMILARITY_MEDIUM: float = 0.25
    GLOBAL_SIMILARITY_HIGH: float = 0.50
    GLOBAL_SIMILARITY_MEDIUM: float = 0.20
    PLAGIARISM_SOURCE_THRESHOLD: float = 0.15
    TOP_GAP_SUGGESTIONS: int = 10


settings = Settings()

# Domain-specific technical patterns (from Indolance + extended AI/GraphRAG/research domains)
DOMAIN_KEYWORD_PATTERNS = [
    r"knowledge\s*graph",
    r"graph\s*rag|graphrag",
    r"retrieval[\s-]*augmented\s*generation|\bRAG\b",
    r"large\s*language\s*model|\bLLM\b",
    r"vector\s*(?:database|store|embedding)s?",
    r"multi[\s-]*hop\s*reasoning",
    r"query\s*expansion",
    r"prior[\s-]*art",
    r"semantic\s*(?:search|similarity)",
    r"cosine\s*similarity",
    r"TF[\s-]*IDF",
    r"neo4j|qdrant|pinecone|chromadb",
    r"ATECC608[AB]?",
    r"TPM\s*2\.0",
    r"\bHSM\b|\bPCAP\b",
    r"IEEE\s*802\.\d+\w*",
    r"TCP/IP|MQTT|CoAP|Zigbee|LoRa(?:WAN)?",
    r"Bluetooth\s*(?:LE|Low\s*Energy)?|Wi-?Fi",
    r"(?:deep|machine)\s*learning",
    r"neural\s*network",
    r"\b(?:CNN|RNN|LSTM|GAN|NLP|IoT|FPGA|RTOS|AES|RSA|ECC)\b",
    r"transformer|TensorFlow|PyTorch|Keras|LangChain|LlamaIndex",
    r"reinforcement\s*learning|computer\s*vision|natural\s*language\s*processing",
    r"Raspberry\s*Pi|Arduino|ESP32|ESP8266|embedded\s*system",
    r"intrusion\s*detection|zero[\s-]*trust|blockchain|encryption",
    r"Docker|Kubernetes|microservice|CI/CD|serverless",
    r"edge\s*computing|digital\s*twin|quantum\s*computing|autonomous\s*vehicle",
]
