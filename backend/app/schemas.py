"""Pydantic schemas aligned with CogniGap frontend (lib/api.js) and Indolance endpoints."""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    idea: str = Field(..., min_length=5, description="Informal project idea description")


class ConceptOverlap(BaseModel):
    name: str
    papers: float = Field(ge=0.0, le=1.0)
    patents: float = Field(ge=0.0, le=1.0)
    code: float = Field(ge=0.0, le=1.0)


class WorkOverlap(BaseModel):
    title: str
    source: Literal["arxiv", "patent", "github"]
    url: str
    similarity: float = Field(ge=0.0, le=1.0)
    concepts: List[str] = Field(default_factory=list)


class Baselines(BaseModel):
    keyword: int = Field(ge=0, le=100)
    naive_rag: int = Field(ge=0, le=100)
    cognigap: int = Field(ge=0, le=100)


class AnalyzeResponse(BaseModel):
    expanded_queries: List[str]
    originality_score: int = Field(ge=0, le=100)
    concepts: List[ConceptOverlap]
    overlaps: List[WorkOverlap]
    gaps: List[str]
    baselines: Baselines
    details: Optional[Dict[str, Any]] = None


class LocalScanRequest(BaseModel):
    directories: Optional[List[str]] = None
