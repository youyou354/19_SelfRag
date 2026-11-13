# Self-RAG (IR 2 seminar, paper 1)

Pair implementation of [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)
(Asai et al., ICLR 2024) with `selfrag/selfrag_llama2_7b` in 4-bit on a Colab T4.

| Notebook | What it does |
|---|---|
| `Self_RAG.ipynb` | Reproduction on a PopQA subset: retrieval off, retrieval on (best of 5 passages by the critique score), adaptive retrieval. |
| `SelfRAG_Reranker_BEIR.ipynb` | IsREL / IsSUP token probabilities as a passage scorer, evaluated as a reranker of the BM25 top-k on SciFact and NFCorpus (nDCG@10) against the course cross-encoder baseline. |

## Run

Open a notebook in Colab, choose the T4 GPU runtime, run all cells.

The reranker notebook clones the [shared testbed](https://github.com/kimgerdes/ir2-testbed), takes its BM25 candidates and
cross-encoder baseline, caches the Self-RAG scores on Google Drive (an interrupted run resumes), and writes
`runs/<dataset>.json`, `reranker_results.csv` and the testbed's `results.json`.
`MAX_DEPTH` in the configuration cell sets how many candidates are reranked (100 = same depth as the official baseline).
