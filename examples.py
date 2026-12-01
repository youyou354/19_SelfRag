"""Generation examples for the demo, precomputed. The models of the paper's table answer the same questions on PopQA,
ASQA, SciFact and NFCorpus: Llama2 7B and ChatGPT without and with the 5 passages pasted in (the official baseline
prompts), and Self-RAG 7B and 13B, whose reflection tokens are kept with their probabilities. The experiment asks
Self-RAG 7B the same thing as a question and as a claim. demo.html shows both. From the testbed root:
python pairs/19-self-rag/examples.py --models llama2 selfrag7b    (GPU; about 3 h on a 6 GB laptop GPU)
python pairs/19-self-rag/examples.py --models selfrag13b          (GPU with 10 GB or more, e.g. a Colab T4)
python pairs/19-self-rag/examples.py --models chatgpt             (no GPU: pip install openai, set OPENAI_API_KEY)
Each model has its cache in cache/examples/: the parts can run on different machines, a rerun continues, and every run
rebuilds examples_data.js from all the caches."""
import argparse, gc, json, math, random, re, string, tarfile, urllib.request
import torch
from transformers import StoppingCriteria, StoppingCriteriaList
from method import HERE, save, ranking, testbed

LOCAL = {"llama2": "NousResearch/Llama-2-7b-hf", "selfrag7b": "selfrag/selfrag_llama2_7b", "selfrag13b": "selfrag/selfrag_llama2_13b"}
POOL = {"popqa": 12, "asqa": 6, "scifact": 12}
K, THRESHOLD, WORDS, SEGMENTS = 5, 0.2, 150, 3
DIR = HERE / "cache" / "examples"
INST = {"asqa": "Answer the following question. The question may be ambiguous and have multiple correct answers, and in "
                "that case, you have to provide a long-form answer including all correct answers.",
        "scifact": "Is the following statement correct or not? Say true if it's correct; otherwise say false."}
GROUPS = {"ret": ["[Retrieval]", "[No Retrieval]", "[Continue to Use Evidence]"],
          "rel": ["[Relevant]", "[Irrelevant]"],
          "sup": ["[Fully supported]", "[Partially supported]", "[No support / Contradictory]"],
          "use": [f"[Utility:{i}]" for i in range(5, 0, -1)]}
POPQA_CLAIM = [(r"What is the capital of (.+)\?", "The capital of {} is {}."), (r"What is (.+) the capital of\?", "{} is the capital of {}."),
               (r"What is (.+)'s occupation\?", "{}'s occupation is {}."), (r"In what city was (.+) born\?", "{} was born in {}."),
               (r"In what country is (.+)\?", "{} is in {}."), (r"Who is the author of (.+)\?", "The author of {} is {}."),
               (r"What sport does (.+) play\?", "{} plays {}."), (r"What genre is (.+)\?", "The genre of {} is {}."),
               (r"Who was the director of (.+)\?", "{} was directed by {}."), (r"Who was the producer of (.+)\?", "{} was produced by {}."),
               (r"Who was the composer of (.+)\?", "The composer of {} is {}."), (r"Who was the screenwriter for (.+)\?", "The screenwriter of {} is {}."),
               (r"What is the religion of (.+)\?", "The religion of {} is {}."), (r"Who is the father of (.+)\?", "The father of {} is {}."),
               (r"Who is the mother of (.+)\?", "The mother of {} is {}.")]
NFCORPUS_CLAIM = {"PLAIN-143": "Dental X-rays are safe.", "PLAIN-196": "We should avoid titanium dioxide.",
                  "PLAIN-2": "Cholesterol statin drugs cause breast cancer.", "PLAIN-2450": "Organic foods are safer.",
                  "PLAIN-2470": "Milk is good for our bones.", "PLAIN-2540": "Cholesterol size matters.",
                  "PLAIN-2590": "Vegetarians get enough protein.", "PLAIN-2670": "Caramel color is carcinogenic.",
                  "PLAIN-270": "Caffeinated tea is dehydrating.", "PLAIN-2780": "Fruit and nut bars cause weight gain.",
                  "PLAIN-3131": "Avocados are good for you.", "PLAIN-3191": "Distilled fish oil is toxin-free."}


def from_tar(url, name):
    with urllib.request.urlopen(url) as r, tarfile.open(fileobj=r, mode="r|*") as tar:
        for m in tar:
            if m.name.endswith(name):
                return tar.extractfile(m).read()


def testbed_passages(name, q):
    corpus, _, qrels = testbed.load(name)
    docs = ranking(testbed.baseline_run(name, "bm25"), q)[:K]
    return {"passages": [[corpus[d]["title"], " ".join(corpus[d]["text"].split()[:WORDS])] for d in docs],
            "labels": [int(qrels[q].get(d, 0) > 0) for d in docs]}


def build_items():
    """Generation items (gen) and experiment items (pair, form), each with its 5 passages and their labels:
    contains a gold answer (PopQA, ASQA) or labelled relevant (SciFact, NFCorpus)."""
    from datasets import load_dataset
    items = []
    ds = load_dataset("awinml/popqa_longtail", split="train")
    random.seed(42)
    for i in random.sample(range(len(ds)), len(ds))[:POOL["popqa"]]:
        x, key = ds[i], f"popqa:{ds[i]['id']}"
        p = [[c["title"], c["text"].strip()] for c in x["ctxs"][:K]]
        base = {"ds": "popqa", "passages": p, "labels": [int(any(a in t + " " + s for a in x["answers"])) for t, s in p], "pair": key}
        items.append(base | {"id": key, "q": x["question"], "inst": x["question"], "gold": x["answers"], "gen": True, "form": "question"})
        claim = next((c.format(m[1], x["answers"][0]) for r, c in POPQA_CLAIM if (m := re.fullmatch(r, x["question"]))), None)
        if claim:
            items.append(base | {"id": key + ":claim", "q": claim, "inst": claim, "form": "claim"})

    path = HERE / "asqa_eval_gtr_top100.json"
    if not path.exists():
        path.write_bytes(from_tar("https://huggingface.co/datasets/princeton-nlp/ALCE-data/resolve/main/ALCE-data.tar", path.name))
    for x in json.loads(path.read_text(encoding="utf-8"))[:POOL["asqa"]]:
        p, gold = [[d["title"], d["text"]] for d in x["docs"][:K]], [qa["short_answers"] for qa in x["qa_pairs"]]
        items.append({"id": f"asqa:{x['sample_id']}", "ds": "asqa", "q": x["question"], "inst": INST["asqa"] + "## Input:\n\n" + x["question"],
                      "passages": p, "labels": [int(any(norm(a) in norm(t + " " + s) for g in gold for a in g)) for t, s in p],
                      "gold": gold, "gen": True})

    claims = from_tar("https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz", "claims_dev.jsonl").decode()
    verdict = {}
    for c in map(json.loads, claims.splitlines()):
        found = {s["label"] for ev in c["evidence"].values() for s in ev}
        if len(found) == 1:
            verdict[str(c["id"])] = "true" if found == {"SUPPORT"} else "false"
    queries = testbed.load("scifact")[1]
    for v in ("true", "false"):
        for q in [q for q in queries if verdict.get(q) == v][:POOL["scifact"] // 2]:
            claim, base = queries[q], testbed_passages("scifact", q) | {"ds": "scifact"}
            question = "Is it true that " + (claim[0].lower() + claim[1:] if claim[1:2].islower() else claim).rstrip(". ") + "?"
            items.append(base | {"id": f"scifact:{q}", "q": claim, "inst": INST["scifact"] + "\n\n## Input:\n\n" + claim, "gold": v, "gen": True})
            items.append(base | {"id": f"scifact:{q}:claim", "q": claim, "inst": claim, "pair": f"scifact:{q}", "form": "claim"})
            items.append(base | {"id": f"scifact:{q}:question", "q": question, "inst": question, "pair": f"scifact:{q}", "form": "question"})

    queries = testbed.load("nfcorpus")[1]
    for q, claim in NFCORPUS_CLAIM.items():
        base = testbed_passages("nfcorpus", q) | {"ds": "nfcorpus", "pair": f"nfcorpus:{q}"}
        items.append(base | {"id": f"nfcorpus:{q}", "q": queries[q], "inst": queries[q], "gen": True, "form": "question"})
        items.append(base | {"id": f"nfcorpus:{q}:claim", "q": claim, "inst": claim, "form": "claim"})
    return items


def norm(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def clean(text):
    text = re.sub(r"<paragraph>.*?</paragraph>", "", text.replace("</s>", ""), flags=re.S)
    return re.sub(r"\[(Retrieval|No Retrieval|Continue to Use Evidence|Relevant|Irrelevant|Fully supported|"
                  r"Partially supported|No support / Contradictory|Utility:\d)\]", " ", text).strip()


def judge(it, text):
    """1 for a right answer, 0 for a wrong one: PopQA contains a gold answer (the paper's match), ASQA the share of
    its readings answered (str-em), SciFact the right verdict first. None for NFCorpus and the experiment."""
    if not it.get("gen") or it["ds"] == "nfcorpus":
        return None
    t = clean(text)
    if it["ds"] == "popqa":
        return float(any(a in t for a in it["gold"]))
    if it["ds"] == "asqa":
        return sum(any(norm(a) in norm(t) for a in g) for g in it["gold"]) / len(it["gold"])
    low, other = t.lower(), "false" if it["gold"] == "true" else "true"
    return float(it["gold"] in low and (other not in low or low.index(it["gold"]) < low.index(other)))


def base_prompt(inst, passages=None):
    """prompt_no_input and prompt_no_input_retrieval of the official run_baseline_lm.py."""
    if not passages:
        return f"### Instruction:\n{inst}\n\n### Response:\n"
    para = "\n".join(f"[{i}] {t}\n{x}" for i, (t, x) in enumerate(passages, 1))
    return ("Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
            f"### Paragraph:\n{para}\n\n### Instruction:\n{inst}\n\n### Response:")


def answer(it, text):
    text = re.split(r"\n\n|###", text.replace("</s>", "").strip())[0].strip()
    return {"text": text, "ok": judge(it, text)}


def load(name):
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    return tok, AutoModelForCausalLM.from_pretrained(name, quantization_config=bnb, device_map="auto").eval()


class StopWhen(StoppingCriteria):
    def __init__(self, stop):
        self.stop = stop

    def __call__(self, ids, scores, **kwargs):
        p = scores[-1].float().softmax(-1)
        return torch.tensor([self.stop(t, p[i]) for i, t in enumerate(ids[:, -1].tolist())], device=ids.device)


@torch.no_grad()
def generate(tok, model, prompts, batch, max_new, stop=None):
    """Greedy continuations: (token ids, distribution at each step, stopped), cut at the end of sequence or before the
    first token where stop(token, distribution) holds."""
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new, max_length=None, do_sample=False, output_scores=True,
                           return_dict_in_generate=True, pad_token_id=tok.pad_token_id,
                           stopping_criteria=StoppingCriteriaList([StopWhen(stop)] if stop else []))
        for b in range(g.sequences.shape[0]):
            ids, probs, stopped = [], [], False
            for s, t in enumerate(g.sequences[b, enc.input_ids.shape[1]:].tolist()):
                p = g.scores[s][b].float().softmax(-1)
                if stop and stop(t, p):
                    stopped = True
                    break
                ids.append(t)
                probs.append(p)
                if t == tok.eos_token_id:
                    break
            out.append((ids, probs, stopped))
    return out


def run_base(key, todo, done, args):
    tok, model = load(LOCAL[key])
    for it in todo:
        res = generate(tok, model, [base_prompt(it["inst"]), base_prompt(it["inst"], it["passages"])], args.batch,
                       300 if it["ds"] == "asqa" else 100)
        done(it, {k: answer(it, tok.decode(ids, skip_special_tokens=True)) for k, (ids, _, _) in zip(("closed", "rag"), res)})


def run_chatgpt(key, todo, done, args):
    from openai import OpenAI
    client = OpenAI()
    for it in todo:
        out = {}
        for k, prompt in (("closed", base_prompt(it["inst"])), ("rag", base_prompt(it["inst"], it["passages"]))):
            r = client.chat.completions.create(model=args.openai_model, messages=[{"role": "user", "content": prompt}],
                                               max_completion_tokens=300 if it["ds"] == "asqa" else 100, temperature=0)
            out[k] = answer(it, r.choices[0].message.content or "")
        done(it, out)


def run_selfrag(key, todo, done, args):
    tok, model = load(LOCAL[key])
    ids = {g: torch.tensor(tok.convert_tokens_to_ids(names), device=model.device) for g, names in GROUPS.items()}
    group_of = {t: g for g, members in ids.items() for t in members.tolist()}
    RET, NORET, CONT = ids["ret"].tolist()

    def wants_retrieval(t, p):
        return t == RET or (t == NORET and ((p[RET] + p[CONT]) / (p[RET] + p[NORET])).item() > THRESHOLD)

    def critique(gen, probs):
        """The text with the distribution of each reflection token it writes, and the critique score of run_short_form.py:
        fluency + IsREL + IsSUP + 0.5 IsUSE."""
        tokens, s = [], {"rel": 0.0, "sup": 0.0, "use": 0.0}
        for t, p in zip(gen, probs):
            if t in group_of:
                g = group_of[t]
                q = (p[ids[g]] / p[ids[g]].sum()).tolist()
                tokens.append([g, [round(x, 3) for x in q]])
                if g in ("rel", "sup", "use"):
                    s[g] = q[0] if g == "rel" else q[0] + 0.5 * q[1] if g == "sup" else sum(w * x for w, x in zip([1, 0.5, 0, -0.5, -1], q))
        seq = math.exp(sum(math.log(p[t].item() + 1e-12) for t, p in zip(gen, probs)) / max(len(gen), 1))
        return {"text": tok.decode(gen, skip_special_tokens=False).replace("</s>", "").strip(), "tokens": tokens,
                "seq": seq, **s, "score": seq + s["rel"] + s["sup"] + 0.5 * s["use"]}

    for it in todo:
        head = f"### Instruction:\n{it['inst']}\n\n### Response:\n"
        with torch.no_grad():
            p = model(**tok(head, return_tensors="pt").to(model.device)).logits[0, -1].float().softmax(-1)
        top = p.topk(6)
        first = {"p_ret": (p[RET] / (p[RET] + p[NORET])).item(), "p_yes": p[RET].item(), "p_no": p[NORET].item(),
                 "top": [[tok.decode([t]), round(x, 4)] for x, t in zip(top.values.tolist(), top.indices.tolist())]}
        long = it["ds"] == "asqa"
        max_new = 300 if long else 100
        off = critique(*generate(tok, model, [head + "[No Retrieval]"], 1, max_new)[0][:2])
        off["ok"] = judge(it, off["text"])
        steps, context = [], head
        for _ in range(SEGMENTS if long else 1):
            res = generate(tok, model, [context + f"[Retrieval]<paragraph>{t}\n{x}</paragraph>" for t, x in it["passages"]],
                           args.batch, max_new, wants_retrieval if long else None)
            cands = [critique(g, probs) | {"more": stopped, "ok": None if long else judge(it, tok.decode(g))} for g, probs, stopped in res]
            best = max(range(len(cands)), key=lambda i: cands[i]["score"])
            steps.append({"cands": cands, "best": best})
            context += cands[best]["text"]
            if not cands[best]["more"]:
                break
        if first["p_ret"] > THRESHOLD:
            chosen = [s["cands"][s["best"]] for s in steps]
            final = {"text": " ".join(c["text"] + (f" [{s['best'] + 1}]" if long else "") for c, s in zip(chosen, steps)),
                     "tokens": [t for c in chosen for t in c["tokens"]]}
        else:
            final = {"text": off["text"], "tokens": off["tokens"]}
        done(it, first | {"threshold": THRESHOLD, "off": off, "steps": steps, "final": final | {"ok": judge(it, final["text"])}})


RUN = {"llama2": run_base, "chatgpt": run_chatgpt, "selfrag7b": run_selfrag, "selfrag13b": run_selfrag}


def write(items):
    caches = {k: json.load(open(DIR / f"{k}.json")) for k in RUN if (DIR / f"{k}.json").exists()}
    rows = [it | {"out": {k: c[it["id"]] for k, c in caches.items() if it["id"] in c}} for it in items]
    data = {"models": {k: c["_name"] for k, c in caches.items()}, "items": rows}
    (HERE / "examples_data.js").write_text("const EXAMPLES = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8")


def main(args):
    DIR.mkdir(parents=True, exist_ok=True)
    path = DIR / "items.json"
    items = json.load(open(path)) if path.exists() else build_items()
    save(items, path)
    for key in args.models:
        cpath = DIR / f"{key}.json"
        cache = json.load(open(cpath)) if cpath.exists() else {"_name": args.openai_model if key == "chatgpt" else LOCAL[key]}
        todo = [it for it in items if it["id"] not in cache and (it.get("gen") or key == "selfrag7b")]

        def done(it, out):
            cache[it["id"]] = out
            save(cache, cpath)
            write(items)
            print(key, it["id"], flush=True)

        if todo:
            RUN[key](key, todo, done, args)
        gc.collect()
        torch.cuda.empty_cache()
    write(items)
    print("open", HERE / "demo.html", "(Generation and Experiment tabs)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="*", choices=RUN, default=[], help="the parts to compute here")
    p.add_argument("--openai-model", default="gpt-3.5-turbo", help="the paper's ChatGPT was gpt-3.5-turbo")
    p.add_argument("--batch", type=int, default=3, help="generations at once (lower it if the GPU runs out of memory)")
    main(p.parse_args())
