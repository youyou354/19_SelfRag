# Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection (Asai et al., ICLR 2024)

Pair 19: Dominika Chojnacka, Youssef El Otmani. Method: `selfrag/selfrag_llama2_7b` (4-bit, no training) reads each query–document pair of the BM25 top-k once and scores it with its reflection tokens: the IsREL logit (`[Relevant]` − `[Irrelevant]`) after the passage, IsSUP (P(Fully) + 0.5 · P(Partially)) with the query as the answer to support, or P(Relevant) + IsSUP. Positions after k keep the BM25 order, so Recall@100 is BM25's. k = 20: on our 6 GB laptop GPU Self-RAG reads one pair in about 2 s, so the top 100 of both datasets would take about 35 h; `ce` itself moves by at most 0.006 nDCG@10 between its top 20 and top 100 (`method.py` prints `ce` on the same top 20). The scores are cached in `cache/`, so `method.py` reruns without a GPU. `reproduce.ipynb`: PopQA long-tail with retrieval off, on and adaptive. `asqa.ipynb`: ASQA with retrieval off and on (segment-level beam search with citations), scored with ALCE (str-em, MAUVE); `asqa_citations.ipynb`: its citation precision and recall, on a 16 GB GPU (Colab T4). `ci.py`: 95% bootstrap confidence intervals and paired tests for PopQA and ASQA from the saved per-question results, on a CPU.

From the testbed root, on a GPU with PyTorch for CUDA (on Windows, set `PYTHONUTF8=1` first):

```
pip install -r requirements.txt -r pairs/19-self-rag/requirements.txt
python pairs/19-self-rag/method.py
python testbed.py score pairs/19-self-rag/runs --method "Self-RAG IsREL (llama2-7b 4-bit), BM25 top-20" --pair 19-self-rag --against ce
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 pairs/19-self-rag/reproduce.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 pairs/19-self-rag/asqa.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 pairs/19-self-rag/asqa_citations.ipynb
python pairs/19-self-rag/ci.py
python pairs/19-self-rag/demo.py
python pairs/19-self-rag/examples.py --models llama2 selfrag7b selfrag13b chatgpt
python pairs/19-self-rag/live.py
```

`demo.py` writes `demo_data.js` from the cached scores; `demo.html` then shows the test queries offline in a browser. `examples.py` precomputes its Generation and Experiment tabs: the paper's models on PopQA, ASQA, SciFact and NFCorpus, with Self-RAG's reflection tokens, and Self-RAG 7B on the same queries as questions and as claims (`chatgpt` needs `OPENAI_API_KEY`, `selfrag13b` a 10 GB GPU). `live.py` opens the same page with a question box: Self-RAG answers any question step by step, on a CPU through llama.cpp (about a minute) or on a GPU. See `demo.md`.
