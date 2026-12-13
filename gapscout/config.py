"""Run settings. Environment variables (or .env) override the defaults."""
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name) or default)


@dataclass
class Config:
    model: str = "gemini-flash-lite-latest"
    max_llm_calls: int = 120
    requests_per_minute: int = 10
    competitors: int = 6
    web_pages_per_competitor: int = 6
    hn_comments_per_competitor: int = 80
    chunks_per_competitor: int = 14
    min_quotes: int = 3
    min_competitors: int = 2
    min_documents: int = 3
    min_gaps: int = 3
    max_rounds: int = 2
    data_dir: Path = field(default=DATA_DIR)

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        load_dotenv(ROOT / ".env")
        cfg = cls(
            model=os.environ.get("GAPSCOUT_MODEL") or cls.model,
            max_llm_calls=_int("GAPSCOUT_MAX_LLM_CALLS", cls.max_llm_calls),
            requests_per_minute=_int("GAPSCOUT_RPM", cls.requests_per_minute),
        )
        for key, value in overrides.items():
            if value is not None:
                setattr(cfg, key, value)
        return cfg
