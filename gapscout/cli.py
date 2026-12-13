"""Command line: run a study, or list the Gemini models the key can use."""
import argparse
import json
import re
import time
from pathlib import Path

from .config import Config
from .graph import build_graph, unique_documents
from .llm import GeminiLLM
from .retrieval import Models
from .sources import Sources


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "market"


def make_parts(cfg: Config):
    llm = GeminiLLM(cfg.model, cfg.data_dir / "llm_cache", cfg.max_llm_calls, cfg.requests_per_minute)
    return llm, Sources(), Models(cfg.data_dir / "models")


def save_run(cfg: Config, state: dict, stats: dict) -> Path:
    out = cfg.data_dir / "runs" / slug(state["market"])
    out.mkdir(parents=True, exist_ok=True)
    dump = lambda items: [i.model_dump() for i in items]
    record = {
        "market": state["market"],
        "stats": stats,
        "competitors": dump(state["competitors"]),
        "documents": dump(unique_documents(state["documents"])),
        "complaints": dump(state.get("complaints", [])),
        "rejected": dump(state.get("rejected", [])),
        "gaps": dump(state.get("gaps", [])),
    }
    (out / "run.json").write_text(json.dumps(record, indent=1))
    (out / "report.md").write_text(state["report"])
    return out


def run_stats(cfg: Config, state: dict, llm, seconds: float, node_seconds: dict) -> dict:
    documents = unique_documents(state["documents"])
    rejected = state.get("rejected", [])
    return {
        "model": cfg.model,
        "seconds": round(seconds, 1),
        "node_seconds": {k: round(v, 1) for k, v in node_seconds.items()},
        "rounds": state["round"],
        "competitors": len(state["competitors"]),
        "documents": len(documents),
        "documents_by_source": {s: sum(d.source == s for d in documents)
                                for s in ("site", "hn", "appstore", "web")},
        "candidates": len(state.get("candidates", [])),
        "verified": len(state.get("complaints", [])),
        "rejected_not_verbatim": sum(not r.reason.startswith("judge") and r.reason != "duplicate quote"
                                     for r in rejected),
        "rejected_by_judge": sum(r.reason.startswith("judge") for r in rejected),
        "rejected_duplicate": sum(r.reason == "duplicate quote" for r in rejected),
        "gaps": len(state.get("gaps", [])),
        "gaps_passed": sum(g.passed for g in state.get("gaps", [])),
        "llm": dict(llm.stats),
    }


def study(cfg: Config, market: str, log=print, on_step=lambda: None):
    """Run the graph; return (final state, output folder, stats)."""
    llm, sources, models = make_parts(cfg)
    graph = build_graph(cfg, llm, sources, models, log=log)
    start = last = time.monotonic()
    node_seconds: dict[str, float] = {}
    state = None
    for mode, payload in graph.stream({"market": market}, stream_mode=["updates", "values"]):
        if mode == "values":
            state = payload
            continue
        now = time.monotonic()
        for node in payload:
            node_seconds[node] = node_seconds.get(node, 0.0) + now - last
        last = now
        on_step()
    stats = run_stats(cfg, state, llm, time.monotonic() - start, node_seconds)
    return state, save_run(cfg, state, stats), stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="gapscout", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="study a market")
    run.add_argument("market")
    run.add_argument("--competitors", type=int)
    run.add_argument("--rounds", type=int, dest="max_rounds")
    sub.add_parser("models", help="list available Gemini models")
    args = parser.parse_args(argv)

    cfg = Config.from_env(competitors=getattr(args, "competitors", None),
                          max_rounds=getattr(args, "max_rounds", None))
    try:
        if args.command == "models":
            llm, _, _ = make_parts(cfg)
            for model in llm.client.models.list():
                if "generateContent" in (model.supported_actions or []):
                    print(model.name)
            return 0
        _, out, stats = study(cfg, args.market)
    except RuntimeError as exc:
        print(f"error: {exc}")
        return 1
    print(json.dumps(stats, indent=1))
    print(f"report: {out / 'report.md'}")
    return 0
