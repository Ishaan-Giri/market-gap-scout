from eval.retrieval_eval import evaluate, markdown, ndcg, precision
from eval.spot_check import sheet
from fakes import FakeModels, document


def test_metrics():
    assert precision(["a", "b", "c"], {"a", "c"}, k=4) == 0.5
    assert ndcg(["a", "b"], {"a"}) == 1.0
    assert 0 < ndcg(["b", "a"], {"a"}) < 1
    assert ndcg(["a"], set()) == 0.0


def test_evaluate_scores_all_four_methods():
    run = {"market": "m", "competitors": [{"name": "Alpha"}],
           "documents": [document("Alpha", "hn", "pricing is too expensive").model_dump()]}

    class Labeller:
        def ask(self, prompt, schema, system=""):
            ids = [line.split("]")[0][1:] for line in prompt.splitlines() if line.startswith("[q")]
            return schema(labels=[{"id": i, "relevant": True} for i in ids])

    result = evaluate(run, Labeller(), FakeModels())
    assert set(result["modes"]) == {"bm25", "dense", "hybrid", "rerank"}
    assert result["modes"]["dense"]["ndcg@5"] == 1.0
    assert "| rerank |" in markdown(result)


def test_spot_check_hides_the_verdicts():
    doc = document("Alpha", "hn", "it crashes on every large pull request we open")
    c = {"competitor": "Alpha", "problem": "crash", "quote": "it crashes on every large",
         "chunk_id": f"{doc.id}-0", "url": "u"}
    run = {"market": "m", "documents": [doc.model_dump()], "complaints": [c],
           "rejected": [{"complaint": c, "reason": "judge: no"}, {"complaint": c, "reason": "duplicate quote"}]}
    text, key = sheet(run)
    assert "accepted" not in text and "rejected" not in text
    assert sorted(k.split()[1] for k in key) == ["accepted", "rejected"]
