# gapscout

Finds unmet needs in a software market from what users actually wrote, and only
reports a gap when the quotes behind it can be checked.

Give it a market name. It finds the main products, collects what people say
about each one, extracts complaints with exact quotes, verifies them, groups them
into gaps and ranks them.

## Pipeline (LangGraph)

```
discover -> research (one parallel branch per product) -> extract -> verify -> synthesize
                ^                                                              |
                +------------ too few gaps with evidence ----------------------+
                                                             otherwise -> report
```

| Step | What happens |
|---|---|
| discover | Gemini proposes searches, then picks the products from the results |
| research | vendor pages, Hacker News comments, App Store reviews, other web pages |
| extract | hybrid retrieval picks passages; Gemini returns complaints as structured JSON |
| verify | the quote must be verbatim in the cited passage, then an LLM judge must accept it |
| synthesize | complaints are grouped into gaps; vendor sites are checked for claims to solve them |
| report | ranked Markdown report plus a `run.json` with every document and rejection |

**Retrieval.** BM25 and dense vectors (bge-small) are merged by reciprocal rank
fusion, then reranked with a MiniLM cross-encoder. Both models run on CPU
through ONNX, so PyTorch is not needed.

**Evidence bar.** A gap is reported only with at least 3 verified quotes from at
least 2 products and 3 different pages or comments. Weaker ones are listed
separately. The judge rejects review articles and promotion of rival products,
and a web page is kept only if it is about the same market as the product.

**Score.** `100 * (0.4*reach + 0.3*severity + 0.3*unmet)`: the share of products
affected, the mean complaint severity, and the share of affected products whose
own site does not claim to solve it. Only sites that could be read are counted.

## Run it

```bash
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
cp .env.example .env          # then add your Gemini API key
./.venv/bin/python -m gapscout run "AI code review tools"
./.venv/bin/streamlit run app/streamlit_app.py
```

The first run downloads the two retrieval models (about 150 MB) into `data/`.
`python -m gapscout models` lists the Gemini models your key can use; set
`GAPSCOUT_MODEL` to change the default. LLM answers are cached on disk and each
run has a call limit (`GAPSCOUT_MAX_LLM_CALLS`).

## Tests and evaluation

```bash
./.venv/bin/python -m pytest        # offline: fake LLM, fake sources, fake models
./.venv/bin/python -m eval.retrieval_eval data/runs/<market>/run.json
./.venv/bin/python -m eval.spot_check data/runs/<market>/run.json
```

`retrieval_eval` compares BM25, dense, fused and reranked retrieval by
precision@5 and nDCG@5. `spot_check` writes a blind sample of accepted and
rejected quotes to label by hand.

## Limits

- Reddit and G2 disallow automated fetching, and the tool obeys `robots.txt`, so
  most user voice comes from Hacker News. That suits developer tools far better
  than consumer markets.
- A verbatim quote proves the text exists, not that its author is a real or
  typical customer.
- Retrieval labels come from an LLM, not from people.
- "Unmet" only reads each vendor's home, pricing and features pages.
