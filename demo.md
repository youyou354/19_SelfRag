# Demo queries (pair 19: Self-RAG reflection tokens as a reranker)

`demo.html` opens offline in any browser. For every SciFact and NFCorpus test query it shows the top 10 of BM25, `ce` (the spring cross-encoder) and Self-RAG IsREL side by side, the three reranking the same BM25 top 100. Relevant documents are green; pointing at a document finds it in the other columns, clicking opens its text. The query list is sorted by nDCG@10 of Self-RAG minus `ce`: hero candidates on top, failures at the bottom.

- **Hero**:
- **Failure**:
- **Wildcard**: the room names a topic, we type it in the search box (`/`) and open a test query that matches. Only test queries have relevance labels, so everyone sees which system wins. Backup:

Fallback recording:
