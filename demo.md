# Demo: Self-RAG as a reranker, side by side with the spring cross-encoder

`demo/demo.html` opens offline in any browser. `python pairs/19-self-rag/demo/live.py` serves the same page with a question box that answers or ranks any query on a laptop CPU (a minute to answer, two to rank ten documents). Each query shows the top 10 of BM25, the cross-encoder and Self-RAG. The two rerankers start from BM25's order and move to their own (↻ Replay). Green: labelled relevant. Click a document for its text and, in the Self-RAG column, the prompt the model read and its P([Relevant]).

## Hero: SciFact 768

*Mercaptopurine is anabolized into the inactive methylmercaptopurine by thiopurine methyltrasnferase (TPMT).*

nDCG@10: BM25 0.32, cross-encoder 0.00, **Self-RAG 1.00**. Claim 70 has the same +1.00, but there BM25 already ranks the relevant abstracts first. The one relevant abstract, *Activating mutations in the NT5C2 nucleotidase gene drive chemotherapy resistance*, shares few words with the claim: BM25 puts it 8th, the cross-encoder 12th. Our reading: Self-RAG knows that NT5C2, like TPMT, acts on thiopurines, and the passage format lets it use that. The margin is thin: P([Relevant]) 0.967 against 0.953 and 0.936 for the next two, both also about mercaptopurine.

## Failure: SciFact 294

*Crossover hot spots are not found within gene promoters in Saccharomyces cerevisiae.*

nDCG@10: BM25 0.63, **cross-encoder 1.00**, Self-RAG 0.00. Claim 3 loses as much (relevant abstract 12th). We show 294 because the abstracts that pass it share its topic, yeast, which makes the cause visible. The relevant abstract (*Mapping Meiotic Single-Strand DNA Reveals a New Landscape of DNA Double-Strand Breaks*) is 2nd for BM25 and 1st for the cross-encoder. Self-RAG gives it 0.85, but ten abstracts score higher, from 0.87 to 0.99 (*Histone acetylation and deacetylation in yeast*), most about yeast and none about crossover hot spots: it drops to 11th. IsREL was trained to ask "is this passage about my question?". On a corpus where every candidate is on topic it does not separate the one that holds the evidence. The same saturation shows over whole datasets: IsREL calls 92% of the SciFact top 20 relevant and 80% on NFCorpus, where it loses 0.028 nDCG@10 to the cross-encoder (p = 0.0003).

## Wildcard

The room proposes a query. If it is a test query, `/` finds it and the labels show who wins. Otherwise we type it in the live box, pick NFCorpus or SciFact, and press **Rank** (BM25 and the cross-encoder at once, Self-RAG reads ten documents in about two minutes) or **Answer** (Self-RAG's decision to retrieve, one answer per passage and its critique, in about a minute).

Backups: NFCorpus PLAIN-2830 *Neurobiology of Artificial Sweeteners* (Self-RAG 0.64 against 0.25), NFCorpus PLAIN-2081 *shelf life* (0.39 against 1.00: a two-word query, and IsREL prefers an abstract on organic fruit quality).

## Generation and Experiment tabs

The Generation tab replays Self-RAG 7B on 42 precomputed items: 12 PopQA, 6 ASQA, 12 SciFact and 12 NFCorpus, with the paper's top 5 passages for PopQA and ASQA and the BM25 top 5 for the others. The line under the question shows each decision. Each candidate answer has its score split into fluency, IsREL, IsSUP and ½ IsUSE. The scenario row picks one example per path: no retrieval, fully, partially and not supported.

- **Hero**, PopQA *Who is the author of Time to Come?* P(Retrieve) 0.64. Five passages, five different authors, all tagged Relevant and Fully supported. The scores still separate them: 3.36 for August Derleth (right), 3.23 and below for the others.
- **Failure**, PopQA *In what country is Oscar?* P(Retrieve) 0.10, so it answers from memory: a fictional character, wrong. With the passages its best answer, the Academy Award statuette (3.12), would have been right. The 51 PopQA questions it skips in our reproduction follow this pattern (33% right from memory, 39% with retrieval).
- **Close call**, PopQA *What sport does Francesco Reda play?* No retrieval (0.05), football from memory. With the passages, "a professional cyclist" scores 2.66 and loses to "a professional soccer player" at 2.74. IsSUP is a coin flip on both (0.46 fully supported against 0.47 no support).

The Experiment tab asks 36 of these items twice, as a question and as a claim or statement, with the same passages. The retrieval decision never changes, and IsREL agrees with the labels on as many passages in both forms. The answer changes: *In what city was John Keating born?* gets Hobart (right), *John Keating was born in* gets Chicago (wrong), with P(Retrieve) falling from 0.83 to 0.35. SciFact claim 56 as a plain claim gets "I'm sorry, but I'm not sure what you are asking."

## Fallback recording

[`demo/fallback.mp4`](demo/fallback.mp4), 1 min 46 s, the offline page: the hero and its prompt, the replay, the failure and its ranks, the Generation hero and failure, then question against claim.
