# Demo queries (pair 19: Self-RAG reflection tokens as a reranker)

`demo.html` opens offline in any browser. For every SciFact and NFCorpus test query it shows the top 10 of BM25, `ce` (the spring cross-encoder) and Self-RAG IsREL side by side, the two rerankers reordering the same BM25 top 20. Relevant documents are green; pointing at a document finds it in the other columns, clicking opens its text and, in the Self-RAG column, the exact prompt the model read and its next-token probabilities. The query list is sorted by nDCG@10 of Self-RAG minus `ce`: hero candidates on top, failures at the bottom. "What am I looking at?" explains every element.

`python pairs/19-self-rag/live.py` serves the same page at http://localhost:8000 with a box for any new query, ranked on the spot by the three systems (no relevance labels then). Self-RAG needs a CUDA GPU; the model loads in a few minutes and the page shows how long each system took. On Colab, start it in the background from the testbed root and open the port with `google.colab.output.serve_kernel_port_as_window(8000)`.

The **Generation** tab shows what the reflection tokens do when Self-RAG writes, precomputed by `examples.py` (generation is too slow to run live) on 12 PopQA, 6 ASQA, 12 SciFact and 12 NFCorpus queries. Each query is answered by the models of the paper's table: Llama2 7B and ChatGPT without retrieval, the same with the 5 passages pasted in (the official baseline prompts), Llama2-FT 7B (not released by the authors) and Self-RAG 7B and 13B. Below, Self-RAG's own steps: why it retrieves or not (its first-token probabilities against the 0.2 threshold), then one answer per passage with each reflection token and its probability ([Relevant], [Fully supported], [Utility:5]…) and the critique score that picks the answer; ASQA answers are written segment by segment. For each dataset a hero, a fail and a normal example are picked automatically.

The **Experiment** tab asks Self-RAG 7B the same thing as a question and as a claim, with the same passages: SciFact claims become "Is it true that …?", PopQA questions become the claim with the gold answer, NFCorpus questions become claims written by hand. It compares P(Retrieval), how often IsREL agrees with the labels, and whether the kept passage is a labelled one, per query and overall. Our reranker feeds SciFact's claims to a model trained on questions; this shows whether that matters.

- **Hero**:
- **Failure**:
- **Wildcard**: the room proposes a query. If it matches a test query (search box, `/`), the labels show who wins; otherwise we type it in the live box and read the three top 10s. Backup:

Fallback recording:
