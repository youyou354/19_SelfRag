# Demo queries (pair 19: Self-RAG reflection tokens as a reranker)

`demo.html` opens offline in any browser. For every SciFact and NFCorpus test query it shows the top 10 of BM25, `ce` (the spring cross-encoder) and Self-RAG IsREL side by side, the two rerankers reordering the same BM25 top 20. Relevant documents are green; pointing at a document finds it in the other columns, clicking opens its text and, in the Self-RAG column, the exact prompt the model read and its next-token probabilities. The query list is sorted by nDCG@10 of Self-RAG minus `ce`: hero candidates on top, failures at the bottom. "What am I looking at?" explains every element.

`python pairs/19-self-rag/live.py` serves the same page at http://localhost:8000 with a box for any new query, ranked on the spot by the three systems (no relevance labels then). Self-RAG needs a CUDA GPU; the model loads in a few minutes and the page shows how long each system took. On Colab, start it in the background from the testbed root and open the port with `google.colab.output.serve_kernel_port_as_window(8000)`.

The **Generation** tab shows what the reflection tokens do when Self-RAG writes. On 20 PopQA questions and 4 NFCorpus health questions, precomputed on a GPU by `examples.py` (generation is too slow to run live), it puts three answers side by side: Llama-2-7b-chat alone, the same model with the 5 passages pasted in (standard RAG, the paper's Ret-Llama2-chat baseline) and Self-RAG. Below, Self-RAG's own steps: P([Retrieval]) against the 0.2 threshold, then one answer per passage with each reflection token and its probability ([Relevant], [Fully supported], [Utility:5]…) and the critique score that picks the answer. ✓ means the answer contains a PopQA gold answer.

- **Hero**:
- **Failure**:
- **Wildcard**: the room proposes a query. If it matches a test query (search box, `/`), the labels show who wins; otherwise we type it in the live box and read the three top 10s. Backup:

Fallback recording:
