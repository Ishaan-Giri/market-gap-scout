# Retrieval on: AI meeting assistants

957 user passages, 14 product-query pairs with at least one relevant passage. Labels are from the LLM, not from people.

| Method | Precision@5 | nDCG@5 |
|---|---|---|
| bm25 | 0.229 | 0.433 |
| dense | 0.357 | 0.49 |
| hybrid | 0.329 | 0.49 |
| rerank | 0.371 | 0.559 |
