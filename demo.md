# Demo: Self-RAG as a reranker, side by side with the spring cross-encoder

`demo/demo.html` opens offline in any browser. `python pairs/19-self-rag/demo/live.py` serves the same page with a question box that answers or ranks any query. It runs on the GPU when there is one: Rank reorders the BM25 top 20, each document read as in the evaluation (its first 200 words), and Answer uses 5 passages. On a CPU it reads less (top 10, 80 words, 3 passages) and takes about a minute to answer and 75 s to rank ten documents, with nothing else running. Each query shows the top 10 of BM25, the cross-encoder and Self-RAG. The two rerankers start from BM25's order and move to their own (↻ Replay). Green: labelled relevant. Click a document for its text and, in the Self-RAG column, the prompt the model read and its P([Relevant]). On every tab, each Hero and Failure has a line under the question saying why it wins or fails (`REASONS` in `demo/demo.html`).

## Hero: SciFact 768

*Mercaptopurine is anabolized into the inactive methylmercaptopurine by thiopurine methyltrasnferase (TPMT).*

nDCG@10: BM25 0.32, cross-encoder 0.00, **Self-RAG 1.00**. Claim 70 has the same +1.00, but there BM25 already ranks the relevant abstracts first. The one relevant abstract, *Activating mutations in the NT5C2 nucleotidase gene drive chemotherapy resistance*, shares few words with the claim: BM25 puts it 8th, the cross-encoder 12th. Our reading: Self-RAG knows that NT5C2, like TPMT, acts on thiopurines, and the passage format lets it use that. The margin is thin: P([Relevant]) 0.967 against 0.953 and 0.936 for the next two, both also about mercaptopurine.

## Failure: SciFact 294

*Crossover hot spots are not found within gene promoters in Saccharomyces cerevisiae.*

nDCG@10: BM25 0.63, **cross-encoder 1.00**, Self-RAG 0.00. Claim 3 loses as much (relevant abstract 12th). We show 294 because the abstracts that pass it share its topic, yeast, which makes the cause visible. The relevant abstract (*Mapping Meiotic Single-Strand DNA Reveals a New Landscape of DNA Double-Strand Breaks*) is 2nd for BM25 and 1st for the cross-encoder. Self-RAG gives it 0.85, but ten abstracts score higher, from 0.87 to 0.99 (*Histone acetylation and deacetylation in yeast*), most about yeast and none about crossover hot spots: it drops to 11th. IsREL was trained to ask "is this passage about my question?". On a corpus where every candidate is on topic it does not separate the one that holds the evidence. The same saturation shows over whole datasets: IsREL calls 92% of the SciFact top 20 relevant and 80% on NFCorpus, where it loses 0.028 nDCG@10 to the cross-encoder (p = 0.0003).

## Wildcard

The room proposes a query. If it is a test query, `/` finds it and the labels show who wins. Otherwise we type it in the live box, pick NFCorpus, SciFact or Wikipedia, and press **Rank**: BM25 and the cross-encoder at once, then Self-RAG reads the 20 documents on the GPU. No labels exist for a new query, so the room judges. **Answer** instead shows Self-RAG's decision to retrieve, one answer per passage and its critique. Either button prepares the other mode in the background, after its own: a dot pulses on the other button, then turns green, and switching shows it at once. NFCorpus stores 40 abstracts twice under two ids: the live search keeps one, and the precomputed rankings label the second copy.

Backups: NFCorpus PLAIN-2470 *Is Milk Good for Our Bones?* (Self-RAG 0.70 against 0.58, BM25 0.38, the wildcard of the recording), PLAIN-2830 *Neurobiology of Artificial Sweeteners* (0.64 against 0.25), PLAIN-2081 *shelf life* (0.39 against 1.00: a two-word query, and IsREL prefers an abstract on organic fruit quality).

## PopQA tab

Self-RAG as a reranker on PopQA (`demo/popqa_rank.py`, about 20 min on a CPU): 12 questions with Contriever's top 10, where a passage counts as relevant when it holds a gold answer. Self-RAG 7B runs in 4-bit here. Mean nDCG@10: Contriever 0.793, cross-encoder 0.826, Self-RAG 0.793 (4 better than the cross-encoder, 3 tied, 5 worse). Hero: *In what country is Oscar?* (+0.18), the Generation failure. Failure: *Who is the author of Time to Come?* (−0.27): IsREL puts an unrelated American author (0.989) above the passage that names August Derleth (0.983).

## Generation and Experiment tabs

These two tabs are not among the three demo queries. They serve the question round, or the wait during a live query.

The Generation tab replays Self-RAG 7B and the Llama2 7B base model, from memory and with the same 5 passages, on 42 precomputed items: 12 PopQA, 6 ASQA, 12 SciFact and 12 NFCorpus. PopQA and ASQA use the paper's top 5 passages, the others the BM25 top 5. Both models ran in 4-bit on a laptop CPU. Under the question, a line shows each of Self-RAG's decisions. Each candidate answer has its score split into fluency, IsREL, IsSUP and ½ IsUSE. The scenario row picks one example per path: no retrieval, fully, partially and not supported.

On these items Llama2 gets 3 of 12 PopQA questions right from memory and 6 with the passages, Self-RAG 7. On SciFact Llama2 says "True" to every claim (6 of 12 right). With the passages it writes nothing for 4 claims and gets 3 right. Self-RAG gets 9. On ASQA Llama2 with passages covers more readings (28%) than Self-RAG (19%), mostly by listing the passage titles. These are examples, not an evaluation.

- **Hero**, PopQA *In what city was John Keating born?* Llama2 says Boston, and with the passages it copies them back. Self-RAG retrieves (0.83) and writes one answer per passage: County Mayo twice, Chicago, St. Paul, Hobart. All five are tagged Relevant and Fully supported. Hobart (right) wins by 0.01: 3.40 against 3.39 for Chicago.
- **Failure**, PopQA *In what country is Oscar?* Llama2 says the United States, with and without passages. Self-RAG does not retrieve (0.10) and answers from memory: a fictional character, wrong. With the passages its best answer, the Academy Award statuette (3.12), would have been right. The 51 PopQA questions it skips in our reproduction follow this pattern (33% right from memory, 39% with retrieval).
- **Close call**, PopQA *What sport does Francesco Reda play?* No retrieval (0.05), football from memory. With the passages, "a professional cyclist" scores 2.66 and loses to "a professional soccer player" at 2.74. IsSUP is a coin flip on both (0.46 fully supported against 0.47 no support).
- **README figure**, PopQA *Who is the author of Time to Come?* Five passages, five different authors, all tagged Relevant and Fully supported. The scores keep August Derleth (right) at 3.36, against 3.23 and below.

The Experiment tab asks 36 of these items twice, as a question and as a claim or statement, with the same passages. The retrieval decision never changes, and IsREL agrees with the labels on as many passages in both forms. The answers change, in both directions. *In what country is Oscar?* gets a fictional character (wrong) and *Oscar is located in* gets the United States (right), both from memory. *In what city was John Keating born?* gets Hobart and *John Keating was born in* gets Chicago: the two answers were 0.01 apart, and the rewording swaps them (3.42 against 3.29). SciFact claim 56 as a plain claim gets "I'm sorry, but I'm not sure what you are asking."

## Fallback recording

[`demo/fallback.mp4`](demo/fallback.mp4), 1 min 42 s, the offline page. The three queries: the hero with its prompt and the replay, the failure and its ranks, a wildcard found with the search box (*Is Milk Good for Our Bones?*). Then the Generation hero (Hobart by 0.01) and failure (Oscar), and the question against the statement.
