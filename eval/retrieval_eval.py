"""Compare BM25, dense, fused and reranked retrieval on a finished run.

    python -m eval.retrieval_eval data/runs/<market>/run.json

Relevance labels come from the LLM, over the pooled top results of all four
methods. They are not human ground truth.
"""
import json
import math
import sys
from pathlib import Path

from gapscout.analyze import COMPLAINT_QUERIES, DATA_RULE
from gapscout.config import Config
from gapscout.llm import GeminiLLM
from gapscout.models import USER_SOURCES, Document, RelevanceList
from gapscout.retrieval import HybridIndex, Models, chunk_document

MODES = ("bm25", "dense", "hybrid", "rerank")
K = 5


def precision(ids: list[str], relevant: set[str], k: int = K) -> float:
    return sum(i in relevant for i in ids[:k]) / k


def ndcg(ids: list[str], relevant: set[str], k: int = K) -> float:
    gain = sum(1 / math.log2(rank + 2) for rank, i in enumerate(ids[:k]) if i in relevant)
    best = sum(1 / math.log2(rank + 2) for rank in range(min(len(relevant), k)))
    return gain / best if best else 0.0


def evaluate(run: dict, llm, models) -> dict:
    scores = {m: {"precision": [], "ndcg": []} for m in MODES}
    chunk_total = 0
    for competitor in run["competitors"]:
        name = competitor["name"]
        chunks = [k for d in run["documents"]
                  if d["competitor"] == name and d["source"] in USER_SOURCES
                  for k in chunk_document(Document(**d))]
        if not chunks:
            continue
        chunk_total += len(chunks)
        index = HybridIndex(chunks, models)
        results = {(q, m): [c.id for c in index.search(query, k=K, mode=m)]
                   for q, query in enumerate(COMPLAINT_QUERIES) for m in MODES}
        by_id = {c.id: c for c in chunks}
        pool = sorted({(q, cid) for (q, _), ids in results.items() for cid in ids})
        items = "\n\n".join(f"[q{q}|{cid}] search: {COMPLAINT_QUERIES[q]}\npassage: {by_id[cid].text}"
                            for q, cid in pool)
        answer = llm.ask(
            f"Product: {name}\nFor every item say whether the passage reports a user problem with "
            "this product that matches the search. Return each id exactly as written, without "
            f"brackets.\n<data>\n{items}\n</data>", RelevanceList, system=DATA_RULE)
        positive = {label.id.strip("[]") for label in answer.labels if label.relevant}
        for q in range(len(COMPLAINT_QUERIES)):
            relevant = {cid for qq, cid in pool if qq == q and f"q{q}|{cid}" in positive}
            if not relevant:
                continue
            for mode in MODES:
                scores[mode]["precision"].append(precision(results[(q, mode)], relevant))
                scores[mode]["ndcg"].append(ndcg(results[(q, mode)], relevant))
    mean = lambda values: round(sum(values) / len(values), 3) if values else 0.0
    return {
        "market": run["market"], "chunks": chunk_total,
        "queries_scored": len(scores["bm25"]["ndcg"]),
        "modes": {m: {"precision@5": mean(v["precision"]), "ndcg@5": mean(v["ndcg"])}
                  for m, v in scores.items()},
    }


def markdown(result: dict) -> str:
    lines = [f"# Retrieval on: {result['market']}", "",
             f"{result['chunks']} user passages, {result['queries_scored']} product-query pairs "
             "with at least one relevant passage. Labels are from the LLM, not from people.", "",
             "| Method | Precision@5 | nDCG@5 |", "|---|---|---|"]
    lines += [f"| {m} | {v['precision@5']} | {v['ndcg@5']} |" for m, v in result["modes"].items()]
    return "\n".join(lines) + "\n"


def main():
    path = Path(sys.argv[1])
    cfg = Config.from_env()
    llm = GeminiLLM(cfg.model, cfg.data_dir / "llm_cache", cfg.max_llm_calls, cfg.requests_per_minute)
    result = evaluate(json.loads(path.read_text()), llm, Models(cfg.data_dir / "models"))
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / f"{path.parent.name}-retrieval.md").write_text(markdown(result))
    (out / f"{path.parent.name}-retrieval.json").write_text(json.dumps(result, indent=1))
    print(markdown(result))


if __name__ == "__main__":
    main()
