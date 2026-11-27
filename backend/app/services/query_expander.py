"""LLM Query Expansion & Concept Extraction Engine (with deterministic NLP ontology fallback)."""

import json
import re
from typing import Any, Dict, List, Tuple

import httpx

from app.core.config import DOMAIN_KEYWORD_PATTERNS, settings
from app.core.text_utils import extract_words, logger

# Domain ontology mapping everyday student phrasing -> formal scientific/patent vocabulary
JARGON_ONTOLOGY: List[Tuple[str, str, str]] = [
    (r"already exists|check.*idea|original|novelty|plagiarism|overlap",
     "prior-art novelty detection and semantic overlap analysis", "Novelty & prior-art"),
    (r"chatbot|answers.*questions|q&a|qa|ask.*pdf|our pdfs",
     "retrieval-augmented generation for document question answering", "Document RAG"),
    (r"attendance|college|student|university|campus|timetable",
     "academic institutional knowledge management and administrative QA", "Academic domain QA"),
    (r"drone|uav|quadcopter|aerial",
     "unmanned aerial vehicle autonomous perception and telemetry", "UAV & aerial sensing"),
    (r"crop|plant|leaf|farm|agriculture|spray|pesticide|fertilizer",
     "precision agriculture phytopathology and automated variable-rate spraying", "Precision agriculture"),
    (r"disease|diagnos|detect.*from.*photo|image|camera|vision",
     "convolutional computer vision classification and diagnostic inference", "Visual classification"),
    (r"iot|sensor|esp32|raspberry\s*pi|arduino|edge",
     "resource-constrained edge computing and IoT sensor networks", "Edge IoT architecture"),
    (r"security|hack|intrusion|encrypt|zero[\s-]*trust|atecc",
     "cryptographic hardware security and anomaly intrusion detection", "Security & cryptography"),
    (r"traffic|network|packet|pcap|wifi|mqtt",
     "deep packet inspection and network telemetry anomaly detection", "Network telemetry"),
    (r"summarize|summary|notes|research paper|literature",
     "automated scholarly summarization and citation graph synthesis", "Scholarly synthesis"),
    (r"recommend|suggest|match|pair|finder",
     "multi-criteria neural ranking and semantic recommendation", "Semantic matching"),
    (r"health|medical|patient|ecg|heart|disease",
     "clinical decision support and biomedical signal diagnostics", "Healthcare diagnostics"),
    (r"traffic|accident|road|vehicle|autonomous|car",
     "intelligent transportation perception and collision avoidance", "Autonomous mobility"),
    (r"voice|speech|audio|whisper|transcrib",
     "automatic speech recognition and acoustic transformer modeling", "Speech processing"),
    (r"fraud|fake|scam|deepfake|phishing",
     "adversarial media forensics and behavioral fraud detection", "Trust & forensics"),
]

SYSTEM_PROMPT = """You are CogniGap's Query Expansion Engine.
Translate an informal student or developer project description into formal scientific, engineering, and patent terminology.
Return ONLY valid JSON with this exact shape:
{
  "expanded_queries": ["3 to 4 formal technical search queries suitable for ArXiv, Google Patents, and GitHub"],
  "concepts": ["4 to 6 concise core technical concept labels (2-3 words each) representing the architecture"],
  "formal_summary": "1-sentence formal engineering problem statement"
}"""


class QueryExpanderService:
    """Translates informal ideas into formal search queries and architectural concepts."""

    def __init__(self) -> None:
        self.compiled_patterns = [re.compile(p, re.IGNORECASE) for p in DOMAIN_KEYWORD_PATTERNS]

    def active_provider(self) -> str:
        if settings.GEMINI_API_KEY:
            return "gemini"
        if settings.OPENAI_API_KEY:
            return "openai"
        if settings.GROQ_API_KEY:
            return "groq"
        return "local-ontology"

    async def expand(self, idea: str) -> Dict[str, Any]:
        """Expand an informal idea via configured LLM or fall back to local ontology NLP."""
        provider = self.active_provider()
        if provider != "local-ontology":
            llm_result = await self._call_llm(provider, idea)
            if llm_result:
                llm_result["provider"] = provider
                return llm_result

        return self._local_ontology_expand(idea)

    async def _call_llm(self, provider: str, idea: str) -> Dict[str, Any] | None:
        user_msg = f"Informal project idea:\n{idea.strip()}"
        try:
            async with httpx.AsyncClient(timeout=18.0) as client:
                raw_text = ""
                if provider == "gemini":
                    url = (
                        "https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{settings.GEMINI_MODEL}:generateContent?key={settings.GEMINI_API_KEY}"
                    )
                    resp = await client.post(
                        url,
                        json={
                            "contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\n{user_msg}"}]}],
                            "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"},
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                else:
                    endpoint = (
                        "https://api.openai.com/v1/chat/completions"
                        if provider == "openai"
                        else "https://api.groq.com/openai/v1/chat/completions"
                    )
                    key = settings.OPENAI_API_KEY if provider == "openai" else settings.GROQ_API_KEY
                    model = settings.OPENAI_MODEL if provider == "openai" else settings.GROQ_MODEL
                    resp = await client.post(
                        endpoint,
                        headers={"Authorization": f"Bearer {key}"},
                        json={
                            "model": model,
                            "temperature": 0.2,
                            "messages": [
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": user_msg},
                            ],
                        },
                    )
                    resp.raise_for_status()
                    raw_text = resp.json()["choices"][0]["message"]["content"]

                parsed = self._parse_json_block(raw_text)
                if parsed and parsed.get("expanded_queries") and parsed.get("concepts"):
                    return {
                        "expanded_queries": [str(q).strip() for q in parsed["expanded_queries"][:4] if str(q).strip()],
                        "concepts": [str(c).strip() for c in parsed["concepts"][:6] if str(c).strip()],
                        "formal_summary": str(parsed.get("formal_summary", "")).strip(),
                    }
        except Exception as exc:
            logger.warning("LLM expansion (%s) failed (%s); using local ontology fallback.", provider, exc)
        return None

    @staticmethod
    def _parse_json_block(text: str) -> Dict[str, Any] | None:
        cleaned = text.strip()
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return None
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

    def _local_ontology_expand(self, idea: str) -> Dict[str, Any]:
        """Deterministic jargon-to-technical-ontology translator for offline/zero-key runs."""
        text = (idea or "").strip()
        lower = text.lower()

        queries: List[str] = []
        concepts: List[str] = []

        for pattern, formal_phrase, concept_label in JARGON_ONTOLOGY:
            if re.search(pattern, lower):
                if formal_phrase not in queries:
                    queries.append(formal_phrase)
                if concept_label not in concepts:
                    concepts.append(concept_label)

        # Match explicit domain keywords from Indolance's regex taxonomy
        for pat in self.compiled_patterns:
            m = pat.search(text)
            if m:
                term = re.sub(r"\s+", " ", m.group(0).strip())
                label = term.title() if term.islower() else term
                if label.lower() not in {c.lower() for c in concepts}:
                    concepts.append(label)

        # Extract salient noun/domain words from the idea itself
        tokens = extract_words(text, min_length=3)
        unique_tokens: List[str] = []
        for t in tokens:
            if t not in unique_tokens:
                unique_tokens.append(t)

        # Ensure at least 3 formal queries
        if unique_tokens:
            core_phrase = " ".join(unique_tokens[:6])
            if len(queries) < 3:
                queries.append(f"automated {core_phrase} system architecture")
            if len(queries) < 3 and len(unique_tokens) >= 2:
                queries.append(f"machine learning optimization for {' '.join(unique_tokens[:4])}")
            if len(queries) < 3:
                queries.append(f"open-source implementation of {core_phrase}")

        if not queries:
            queries = [
                "automated semantic analysis and knowledge graph reasoning",
                "multi-domain prior-art retrieval system",
                "applied machine learning software architecture",
            ]

        # Ensure 4-6 concise concepts for a rich Blindspot Matrix
        i = 0
        while len(concepts) < 5 and i < len(unique_tokens):
            if i + 1 < len(unique_tokens):
                cand = f"{unique_tokens[i].title()} {unique_tokens[i + 1].title()}"
                i += 2
            else:
                cand = unique_tokens[i].title()
                i += 1
            if cand.lower() not in {c.lower() for c in concepts}:
                concepts.append(cand)

        if len(concepts) < 4:
            for default_c in ("System Architecture", "Semantic Retrieval", "Domain Automation", "Data Pipeline"):
                if len(concepts) >= 4:
                    break
                if default_c.lower() not in {c.lower() for c in concepts}:
                    concepts.append(default_c)

        return {
            "expanded_queries": queries[:4],
            "concepts": concepts[:6],
            "formal_summary": queries[0].capitalize(),
            "provider": "local-ontology",
        }
