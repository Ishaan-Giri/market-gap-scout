"""The LangGraph pipeline.

discover -> research (one branch per competitor, in parallel) -> extract -> verify
         -> synthesize -> research again if too few gaps have evidence, else report
"""
import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import analyze, verify
from .config import Config
from .models import USER_SOURCES, Complaint, Competitor, Document, Gap, Rejection
from .report import render
from .retrieval import HybridIndex, chunk_document
from .sources import domain


class State(TypedDict, total=False):
    market: str
    round: int
    competitors: list[Competitor]
    documents: Annotated[list[Document], operator.add]
    candidates: Annotated[list[Complaint], operator.add]
    read_chunks: Annotated[list[str], operator.add]  # passages already sent for extraction
    complaints: Annotated[list[Complaint], operator.add]
    rejected: Annotated[list[Rejection], operator.add]
    gaps: list[Gap]
    report: str


def unique_documents(documents: list[Document]) -> list[Document]:
    return list({d.id: d for d in documents}.values())


def chunks_for(documents: list[Document], competitor: str, sources: tuple[str, ...]):
    return [chunk for d in unique_documents(documents)
            if d.competitor == competitor and d.source in sources
            for chunk in chunk_document(d)]


def build_graph(cfg: Config, llm, sources, models, log=print):
    def discover(state: State):
        competitors = analyze.discover(state["market"], cfg.competitors, llm, sources)
        if not competitors:
            raise RuntimeError("no competitors found; try a more specific market name")
        log(f"competitors: {', '.join(c.name for c in competitors)}")
        return {"competitors": competitors, "round": 1}

    def research(task: dict):
        c, round_no = task["competitor"], task["round"]
        start = time.monotonic()
        docs = [] if round_no > 1 else sources.site_pages(c) + sources.app_store(c)
        docs += sources.hacker_news(c, cfg.hn_comments_per_competitor, round_no)
        docs += sources.web_pages(c, cfg.web_pages_per_competitor, round_no, task["vendors"],
                                  task["market"])
        log(f"  {c.name}: {len(docs)} documents in {time.monotonic() - start:.0f}s")
        return {"documents": docs}

    def fan_out(state: State):
        vendors = frozenset(domain(c.website) for c in state["competitors"] if c.website)
        return [Send("research", {"competitor": c, "round": state["round"], "vendors": vendors,
                                  "market": state["market"]})
                for c in state["competitors"]]

    def extract(state: State):
        known = {c.id for c in state.get("candidates", [])}
        already_read = set(state.get("read_chunks", []))
        found, read = [], []
        for c in state["competitors"]:
            chunks = [k for k in chunks_for(state["documents"], c.name, USER_SOURCES)
                      if k.id not in already_read]
            chosen = analyze.select_chunks(HybridIndex(chunks, models), cfg.chunks_per_competitor)
            new = [x for x in analyze.extract(c.name, chosen, llm) if x.id not in known]
            known.update(x.id for x in new)
            found += new
            read += [k.id for k in chosen]
            log(f"  {c.name}: {len(new)} candidate complaints from {len(chosen)} passages")
        return {"candidates": found, "read_chunks": read}

    def check(state: State):
        judged = {c.id for c in state.get("complaints", [])}
        judged |= {r.complaint.id for r in state.get("rejected", [])}
        quotes = [(verify.bare_quote(c.quote), c.url) for c in state.get("complaints", [])]
        fresh, repeats = [], []
        for c in state.get("candidates", []):
            if c.id in judged:
                continue
            if verify.is_repeat(c.quote, c.url, quotes):
                repeats.append(Rejection(complaint=c, reason="duplicate quote"))
            else:
                quotes.append((verify.bare_quote(c.quote), c.url))
                fresh.append(c)
        chunks = {k.id: k for d in unique_documents(state["documents"]) for k in chunk_document(d)}
        verbatim, missing = verify.check_verbatim(fresh, chunks)
        kept, unsupported = verify.judge(verbatim, chunks, llm)
        log(f"verified {len(kept)} of {len(fresh)} new candidates "
            f"({len(missing)} not verbatim, {len(unsupported)} rejected by judge)")
        return {"complaints": kept, "rejected": repeats + missing + unsupported}

    def synthesize(state: State):
        complaints = {c.id: c for c in state.get("complaints", [])}
        gaps = analyze.group(state["market"], list(complaints.values()), llm)
        indexes = {c.name: HybridIndex(chunks_for(state["documents"], c.name, ("site",)), models)
                   for c in state["competitors"]}
        for gap in gaps:
            gap.passed = analyze.passes_gate(gap, complaints, cfg.min_quotes, cfg.min_competitors,
                                             cfg.min_documents)
            if gap.passed:
                gap.checked = [name for name in gap.competitors if indexes[name].chunks]
                gap.claims = analyze.site_claims(gap, indexes, llm)
            analyze.score(gap, complaints, len(state["competitors"]))
        gaps.sort(key=lambda g: (not g.passed, -g.score, g.title))
        log(f"{sum(g.passed for g in gaps)} of {len(gaps)} gaps have enough evidence")
        return {"gaps": gaps}

    def route(state: State):
        passed = sum(g.passed for g in state["gaps"])
        if passed >= cfg.min_gaps or state["round"] >= cfg.max_rounds:
            return "report"
        return "deepen"

    def deepen(state: State):
        log("not enough evidence yet: searching again")
        return {"round": state["round"] + 1}

    def report(state: State):
        return {"report": render(state)}

    graph = StateGraph(State)
    graph.add_node("discover", discover)
    graph.add_node("research", research)
    graph.add_node("extract", extract)
    graph.add_node("verify", check)
    graph.add_node("synthesize", synthesize)
    graph.add_node("deepen", deepen)
    graph.add_node("report", report)
    graph.add_edge(START, "discover")
    graph.add_conditional_edges("discover", fan_out, ["research"])
    graph.add_edge("research", "extract")
    graph.add_edge("extract", "verify")
    graph.add_edge("verify", "synthesize")
    graph.add_conditional_edges("synthesize", route, ["deepen", "report"])
    graph.add_conditional_edges("deepen", fan_out, ["research"])
    graph.add_edge("report", END)
    return graph.compile()
