# hybrid-search-rag

BM25, TF-IDF cosine search and reciprocal rank fusion, all from scratch in pure Python, run over a small labelled corpus so retrieval quality can be measured instead of guessed. The point is diagnostic: when a RAG answer is wrong, this shows how to tell whether retrieval never brought the evidence in, which is a different failure from the model ignoring evidence it had.

Companion demo for the BlogLLM article "Why Do RAG Answers Fail in Two Different Places?": https://blogllm.com/p/why-rag-answers-fail-in-two-places

## Run it

```bash
pip install matplotlib
python3 main.py
```

Everything except the chart is Python standard library. The run is deterministic, prints the top 3 docs per query for each method, a metrics table, one concrete retrieval failure, and saves a bar chart to `results.png`.

## Setup

- Corpus: 26 short synthetic help-centre style documents written for this demo (account, billing, sync, performance topics). They do not describe any real product.
- Queries: 12 labelled queries with known relevant docs. 6 use keywords that appear in the target doc, 6 paraphrase the target doc in different words.
- Methods: BM25 over an inverted index (k1 = 1.5, b = 0.75), TF-IDF vectors with cosine similarity, and a hybrid that fuses the two rankings with reciprocal rank fusion (k = 60).
- Metrics: recall@3 and MRR, averaged over queries. Docs with a zero score are not returned, so a method can return fewer than 3 docs.

## What the run actually prints

```text
METRICS (mean over queries; MRR uses the full ranking, unmatched = 0)
subset        n  method   recall@3     MRR
all          12  BM25        0.667   0.583
all          12  TF-IDF      0.667   0.625
all          12  Hybrid      0.667   0.583
keyword       6  BM25        1.000   0.917
keyword       6  TF-IDF      1.000   1.000
keyword       6  Hybrid      1.000   0.917
paraphrase    6  BM25        0.333   0.250
paraphrase    6  TF-IDF      0.333   0.250
paraphrase    6  Hybrid      0.333   0.250
```

The one query where the methods disagree: "export csv download file". TF-IDF ranks the short relevant doc first ("CSV export lives under Settings."), BM25 ranks a longer doc that matches more query terms first, and the hybrid follows BM25. That single query is the whole MRR gap between TF-IDF (0.625) and the other two (0.583).

The retrieval failure the run prints:

```text
RETRIEVAL FAILURE
Query: 'get my money back after buying'
Answer exists in bil2: Refunds are issued to the original card within seven business days. Annual subscriptions can be refunded within 14 days of purchase.
Tokens shared by query and bil2: none
  BM25    top-3: sec3, syn6, per2  (relevant doc: not retrieved at all)
  TF-IDF  top-3: sec3, syn6, per2  (relevant doc: not retrieved at all)
  Hybrid  top-3: sec3, syn6, per2  (relevant doc: not retrieved at all)
```

The answer exists in the corpus, but the query shares zero tokens with it, so no lexical method can find it and fusing two lexical rankings does not help. That is a retrieval failure. A generation failure is the opposite case: the evidence is in the retrieved context and the answer is still not supported by it. No language model is run in this demo, so the generation side is shown as a concept only.

![Retrieval metrics by method](results.png)

## Limits

- Tiny synthetic corpus: 26 documents and 12 queries, written for this demo. The numbers show the shape of the failure, not production retrieval quality. One query moving changes MRR by about 0.04.
- TF-IDF is not a neural embedding. Both retrievers here are lexical, so both are blind to synonyms. A real hybrid search setup usually fuses BM25 with dense embeddings, which is exactly the pairing that can catch paraphrases like "get my money back".
- No stemming, so "webhooks" does not match "webhook". Real systems usually stem or lemmatise.
- Each query has exactly one relevant doc, which keeps recall@3 simple but is not how real relevance judgements look.

## Sources

- Robertson and Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009. Elasticsearch documents the same BM25 similarity model: https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity
- Cormack, Clarke and Buettcher, "Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods", SIGIR 2009: https://doi.org/10.1145/1571941.1572114
