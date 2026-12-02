# Demo: Self-RAG as a reranker, side by side with the spring cross-encoder

`demo/demo.html` opens offline in any browser; `python pairs/19-self-rag/demo/live.py` serves the same page with a question box that answers or ranks any query on a laptop CPU (a minute to answer, two to rank ten documents). Each query shows the top 10 of BM25, the cross-encoder and Self-RAG; the two rerankers start from BM25's order and move to their own (↻ Replay). Green: labelled relevant. Click a document for its text and, in the Self-RAG column, the prompt the model read and its P([Relevant]).

## Hero: SciFact 768

*Mercaptopurine is anabolized into the inactive methylmercaptopurine by thiopurine methyltrasnferase (TPMT).*

nDCG@10: BM25 0.32, cross-encoder 0.00, **Self-RAG 1.00**. The one relevant abstract, *Activating mutations in the NT5C2 nucleotidase gene drive chemotherapy resistance*, shares few words with the claim: BM25 puts it 8th, the cross-encoder 12th. Our reading: Self-RAG knows that NT5C2, like TPMT, acts on thiopurines, and the passage format lets it use that. The margin is thin: P([Relevant]) 0.967 against 0.953 and 0.936 for the next two, both also about mercaptopurine.

## Failure: SciFact 294

*Crossover hot spots are not found within gene promoters in Saccharomyces cerevisiae.*

nDCG@10: BM25 0.63, **cross-encoder 1.00**, Self-RAG 0.00. The relevant abstract (*Mapping Meiotic Single-Strand DNA Reveals a New Landscape of DNA Double-Strand Breaks*) is 2nd for BM25 and 1st for the cross-encoder. Self-RAG gives it 0.85, but ten abstracts score higher, from 0.87 to 0.99 (*Histone acetylation and deacetylation in yeast*), most about yeast and none about crossover hot spots: it drops to 11th. IsREL was trained to ask "is this passage about my question?"; on a corpus where every candidate is on topic it does not separate the one that holds the evidence. The same saturation shows over whole datasets: IsREL calls 92% of the SciFact top 20 relevant and 80% on NFCorpus, where it loses 0.028 nDCG@10 to the cross-encoder (p = 0.0003).

## Wildcard

The room proposes a query. If it is a test query, `/` finds it and the labels show who wins. Otherwise we type it in the live box, pick NFCorpus or SciFact, and press **Rank** (BM25 and the cross-encoder at once, Self-RAG reads ten documents in about two minutes) or **Answer** (Self-RAG's decision to retrieve, one answer per passage and its critique, in about a minute).

Backups: NFCorpus PLAIN-2830 *Neurobiology of Artificial Sweeteners* (Self-RAG 0.64 against 0.25), NFCorpus PLAIN-2081 *shelf life* (0.39 against 1.00: a two-word query, and IsREL prefers an abstract on organic fruit quality).

## Fallback recording

Two minutes, the three tabs: `demo/fallback.webm` (link to add once uploaded).
