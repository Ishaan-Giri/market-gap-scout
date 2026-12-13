"""Data passed between graph nodes, and the JSON shapes asked from the LLM."""
import hashlib
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

SourceKind = Literal["site", "hn", "appstore", "web"]
USER_SOURCES = ("hn", "appstore", "web")


def stable_id(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:10]


# An id the LLM sends back. Prompts show ids as [id], so it may keep the brackets.
Ref = Annotated[str, AfterValidator(lambda value: value.strip().strip("[]"))]


class Competitor(BaseModel):
    name: str
    website: str = ""
    summary: str = ""


class Document(BaseModel):
    id: str
    competitor: str
    source: SourceKind
    url: str
    title: str = ""
    text: str


class Chunk(BaseModel):
    id: str
    competitor: str
    source: SourceKind
    url: str
    text: str


class Complaint(BaseModel):
    id: str
    competitor: str
    problem: str
    quote: str
    severity: int = Field(ge=1, le=3)
    chunk_id: str
    url: str
    source: SourceKind


class Rejection(BaseModel):
    complaint: Complaint
    reason: str


class Claim(BaseModel):
    competitor: str
    quote: str
    url: str


class Gap(BaseModel):
    title: str
    description: str
    complaint_ids: list[str]
    competitors: list[str]
    claims: list[Claim] = []
    checked: list[str] = []  # affected vendors whose own site could be read
    reach: float = 0.0
    severity: float = 0.0
    unmet: float = 0.0
    score: float = 0.0
    passed: bool = False


# ---- LLM response shapes -------------------------------------------------

class SearchPlan(BaseModel):
    queries: list[str]


class CompetitorList(BaseModel):
    competitors: list[Competitor]


class ExtractedComplaint(BaseModel):
    chunk_id: Ref
    problem: str
    quote: str
    severity: int


class Extraction(BaseModel):
    complaints: list[ExtractedComplaint]


class Verdict(BaseModel):
    id: Ref
    supported: bool
    reason: str


class Verdicts(BaseModel):
    verdicts: list[Verdict]


class Theme(BaseModel):
    title: str
    description: str
    complaint_ids: list[Ref]


class Themes(BaseModel):
    themes: list[Theme]


class SiteClaim(BaseModel):
    competitor: str
    claims_solution: bool
    chunk_id: Ref
    quote: str


class SiteClaims(BaseModel):
    claims: list[SiteClaim]


class Relevance(BaseModel):
    id: Ref
    relevant: bool


class RelevanceList(BaseModel):
    labels: list[Relevance]
