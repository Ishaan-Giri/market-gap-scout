# Retrieval on: AI code review tools

677 user passages, 22 product-query pairs with at least one relevant passage. Labels are from the LLM, not from people.

| Method | Precision@5 | nDCG@5 |
|---|---|---|
| bm25 | 0.236 | 0.402 |
| dense | 0.309 | 0.407 |
| hybrid | 0.318 | 0.444 |
| rerank | 0.373 | 0.548 |
