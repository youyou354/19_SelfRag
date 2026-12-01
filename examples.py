"""Generation examples for the demo, precomputed on a GPU (about 2 minutes per question on a 6 GB laptop GPU):
Llama-2-7b-chat alone and with the top-5 passages pasted in (standard RAG), next to Self-RAG, whose reflection tokens
are kept with their probabilities. demo.html shows them in its Generation tab. From the testbed root:
python pairs/19-self-rag/examples.py [--popqa 20] [--nfcorpus 4]
A rerun continues where it stopped (cache/examples.json)."""
import argparse, gc, json, math, random, re
import torch
from method import HERE, save, ranking, testbed

SELFRAG, CHAT = "selfrag/selfrag_llama2_7b", "NousResearch/Llama-2-7b-chat-hf"
K, MAX_NEW, THRESHOLD, WORDS = 5, 100, 0.2, 150
GROUPS = {"ret": ["[Retrieval]", "[No Retrieval]", "[Continue to Use Evidence]"],
          "rel": ["[Relevant]", "[Irrelevant]"],
          "sup": ["[Fully supported]", "[Partially supported]", "[No support / Contradictory]"],
          "use": [f"[Utility:{i}]" for i in range(5, 0, -1)]}
CACHE = HERE / "cache" / "examples.json"


def questions(args):
    """The first PopQA questions in the order of reproduce.ipynb, then NFCorpus test queries asked as questions."""
    from datasets import load_dataset
    ds = load_dataset("awinml/popqa_longtail", split="train")
    random.seed(42)
    order = random.sample(range(len(ds)), len(ds))
    items = [{"id": f"popqa:{ds[i]['id']}", "q": ds[i]["question"], "answers": ds[i]["answers"],
              "passages": [[c["title"], c["text"].strip()] for c in ds[i]["ctxs"][:K]]} for i in order[:args.popqa]]
    corpus, queries, _ = testbed.load("nfcorpus")
    bm25 = testbed.baseline_run("nfcorpus", "bm25")
    for q in [q for q in queries if queries[q].endswith("?")][:args.nfcorpus]:
        docs = [corpus[d] for d in ranking(bm25, q)[:K]]
        items.append({"id": f"nfcorpus:{q}", "q": queries[q], "answers": None,
                      "passages": [[d["title"], " ".join(d["text"].split()[:WORDS])] for d in docs]})
    return items


def load(name):
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    return tok, AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto").eval()


@torch.no_grad()
def generate(tok, model, prompts, batch):
    """Greedy continuations, each as (token ids up to the end of sequence, probability distribution at each step)."""
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        g = model.generate(**enc, max_new_tokens=MAX_NEW, max_length=None, do_sample=False, output_scores=True,
                           return_dict_in_generate=True, pad_token_id=tok.pad_token_id)
        for b in range(g.sequences.shape[0]):
            ids = g.sequences[b, enc.input_ids.shape[1]:].tolist()
            n = ids.index(tok.eos_token_id) + 1 if tok.eos_token_id in ids else len(ids)
            out.append((ids[:n], [g.scores[s][b].float().softmax(-1) for s in range(n)]))
    return out


def clean(text):
    text = re.sub(r"<paragraph>.*?</paragraph>", "", text.replace("</s>", ""), flags=re.S)
    return re.sub(r"\[(Retrieval|No Retrieval|Continue to Use Evidence|Relevant|Irrelevant|Fully supported|"
                  r"Partially supported|No support / Contradictory|Utility:\d)\]", "", text).strip()


def judged(text, answers):
    """The answer, and for PopQA whether it contains a gold answer (the paper's metric)."""
    return {"text": text, "ok": None if answers is None else any(a in clean(text) for a in answers)}


def chat_prompt(q, passages=None):
    if not passages:
        return f"[INST] {q} [/INST]"
    ctx = "".join(f"[{i}] {t}\n{x}\n\n" for i, (t, x) in enumerate(passages, 1))
    return f"[INST] Answer the question using these passages.\n\n{ctx}Question: {q} [/INST]"


def baseline(items, cache, args):
    todo = [it for it in items if "chat" not in cache.get(it["id"], {})]
    if not todo:
        return
    tok, model = load(CHAT)
    for it in todo:
        (a, _), (b, _) = generate(tok, model, [chat_prompt(it["q"]), chat_prompt(it["q"], it["passages"])], args.batch)
        cache.setdefault(it["id"], {})["chat"] = {k: judged(tok.decode(x, skip_special_tokens=True).strip(), it["answers"])
                                                  for k, x in (("closed", a), ("rag", b))}
        write(items, cache)
        print("chat", it["id"], flush=True)


def selfrag(items, cache, args):
    todo = [it for it in items if "selfrag" not in cache.get(it["id"], {})]
    if not todo:
        return
    tok, model = load(SELFRAG)
    groups = {g: torch.tensor(tok.convert_tokens_to_ids(names), device=model.device) for g, names in GROUPS.items()}
    group_of = {t: g for g, members in groups.items() for t in members.tolist()}

    def critique(ids, probs, answers):
        """The text with the distribution of each reflection token it emits, and the critique score of run_short_form.py."""
        tokens, s = [], {"rel": 0.0, "sup": 0.0, "use": 0.0}
        for t, p in zip(ids, probs):
            if t not in group_of:
                continue
            g = group_of[t]
            q = (p[groups[g]] / p[groups[g]].sum()).tolist()
            tokens.append([g, [round(x, 3) for x in q]])
            if g == "rel":
                s["rel"] = q[0]
            elif g == "sup":
                s["sup"] = q[0] + 0.5 * q[1]
            elif g == "use":
                s["use"] = sum(w * x for w, x in zip([1, 0.5, 0, -0.5, -1], q))
        seq = math.exp(sum(math.log(p[t].item() + 1e-12) for t, p in zip(ids, probs)) / max(len(ids), 1))
        r = judged(tok.decode(ids, skip_special_tokens=False).replace("</s>", "").strip(), answers)
        return r | {"tokens": tokens, "seq": seq, **s, "score": seq + s["rel"] + s["sup"] + 0.5 * s["use"]}

    for it in todo:
        head = f"### Instruction:\n{it['q']}\n\n### Response:\n"
        with torch.no_grad():
            p = model(**tok(head, return_tensors="pt").to(model.device)).logits[0, -1].float().softmax(-1)
        yes, no = p[groups["ret"][0]].item(), p[groups["ret"][1]].item()
        prompts = [head + "[No Retrieval]"] + [head + f"[Retrieval]<paragraph>{t}\n{x}</paragraph>" for t, x in it["passages"]]
        off, *cands = [critique(ids, probs, it["answers"]) for ids, probs in generate(tok, model, prompts, args.batch)]
        best = max(range(len(cands)), key=lambda i: cands[i]["score"])
        cache.setdefault(it["id"], {})["selfrag"] = {"p_ret": yes / (yes + no), "threshold": THRESHOLD,
                                                     "off": off, "cands": cands, "best": best}
        write(items, cache)
        print("selfrag", it["id"], flush=True)


def write(items, cache):
    save(cache, CACHE)
    rows = [it | cache[it["id"]] for it in items if it["id"] in cache]
    (HERE / "examples_data.js").write_text("const EXAMPLES = " + json.dumps(rows, separators=(",", ":")) + ";\n",
                                           encoding="utf-8")


def main(args):
    items = questions(args)
    cache = json.load(open(CACHE)) if CACHE.exists() else {}
    baseline(items, cache, args)
    gc.collect()
    torch.cuda.empty_cache()
    selfrag(items, cache, args)
    print("open", HERE / "demo.html", "(Generation tab)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--popqa", type=int, default=20, help="PopQA questions")
    p.add_argument("--nfcorpus", type=int, default=4, help="NFCorpus test queries phrased as questions")
    p.add_argument("--batch", type=int, default=3, help="generations at once (lower it if the GPU runs out of memory)")
    main(p.parse_args())
