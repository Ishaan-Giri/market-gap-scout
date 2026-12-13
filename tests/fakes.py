"""Offline stand-ins for the LLM, the sources and the two ONNX models."""
import re

import numpy as np

from gapscout.models import (CompetitorList, Competitor, Document, Extraction, SearchPlan,
                             SiteClaims, Themes, Verdicts, stable_id)
from gapscout.retrieval import tokenize


class FakeModels:
    """Word-hashing embeddings and word-overlap reranking: deterministic, no download."""

    def embed(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in tokenize(text):
                out[row, sum(map(ord, word)) % 64] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def rerank(self, query, texts):
        words = set(tokenize(query))
        return [len(words & set(tokenize(t))) for t in texts]


def document(competitor, source, text, n=0):
    url = f"https://example.com/{competitor}/{source}/{n}"
    return Document(id=stable_id(competitor, url), competitor=competitor, source=source,
                    url=url, text=text)


class FakeSources:
    """Each product has one site page and one new user comment per round."""

    def __init__(self, names=("Alpha", "Beta")):
        self.names = names
        self.rounds_seen = []

    def search(self, query, limit=8):
        return [{"url": f"https://example.com/{n}", "title": n, "snippet": ""} for n in self.names]

    def site_pages(self, c):
        return [document(c.name, "site", f"{c.name} gives you reviews with zero false alarms every time.")]

    def app_store(self, c):
        return []

    def hacker_news(self, c, limit, round_no=1):
        self.rounds_seen.append((c.name, round_no))
        return [document(c.name, "hn",
                         f"I dropped {c.name} because it floods every pull request with false alarms {round_no}.",
                         round_no)]

    def web_pages(self, c, limit, round_no=1, vendor_domains=frozenset(), market=""):
        return []


class FakeLLM:
    def __init__(self, names=("Alpha", "Beta"), supported=True):
        self.names = names
        self.supported = supported
        self.stats = {"calls": 0, "cache_hits": 0}

    def ask(self, prompt, schema, system=""):
        self.stats["calls"] += 1
        if schema is SearchPlan:
            return SearchPlan(queries=["code review tools"])
        if schema is CompetitorList:
            return CompetitorList(competitors=[Competitor(name=n, website=f"{n.lower()}.dev")
                                               for n in self.names])
        if schema is Extraction:
            found = re.findall(r"^\[(\w+-\d+)\] (I dropped .*)$", prompt, re.M)
            return Extraction(complaints=[
                {"chunk_id": cid, "problem": "too many false alarms", "quote": text, "severity": 3}
                for cid, text in found])
        if schema is Verdicts:
            ids = re.findall(r"^\[(\w+)\] product:", prompt, re.M)
            return Verdicts(verdicts=[{"id": i, "supported": self.supported, "reason": "fake"}
                                      for i in ids])
        if schema is Themes:
            ids = re.findall(r"^\[(\w+)\]", prompt, re.M)
            return Themes(themes=[{"title": "Noisy reviews", "description": "Fewer false alarms",
                                   "complaint_ids": ids}])
        if schema is SiteClaims:
            hits = re.findall(r"^\[(\w+-\d+)\] \(Alpha\) (.*)$", prompt, re.M)
            return SiteClaims(claims=[{"competitor": "Alpha", "claims_solution": True,
                                       "chunk_id": cid, "quote": text} for cid, text in hits[:1]])
        raise AssertionError(f"unexpected schema {schema}")
