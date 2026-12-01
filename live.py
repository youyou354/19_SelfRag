"""Live demo in demo.html, from the testbed root:
python pairs/19-self-rag/live.py [--port 8000] [--llama2]      then open http://localhost:8000
Reranking tab: any new query ranked on the spot by BM25, ce and Self-RAG. Generation tab: any new question answered by
Self-RAG step by step, on 5 passages from Wikipedia (live search, needs internet) or from SciFact or NFCorpus (BM25).
Self-RAG needs a CUDA GPU; without one, BM25 and ce still run live. --llama2 also loads Llama2 7B for the baselines
(about 10 GB of GPU memory in all); ChatGPT answers too when OPENAI_API_KEY is set and openai is installed.
On Colab, open the port with google.colab.output.serve_kernel_port_as_window(8000)."""
import argparse, importlib.util, json, os, time, urllib.parse, urllib.request
from http.server import HTTPServer, SimpleHTTPRequestHandler
import numpy as np
from method import HERE, DATASETS, load_model, load_scorer, testbed
from demo import SNIPPET
from examples import K, LOCAL, WORDS, SelfRAG, answer, ask_chatgpt, base_prompt, baselines


def has_gpu():
    import torch
    return torch.cuda.is_available()


def preprocessor():
    """testbed.bm25_search's tokenizer: stemmed words without stopwords."""
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer
    from sklearn.feature_extraction.text import CountVectorizer
    nltk.download("stopwords", quiet=True)
    sw, porter, analyze = set(stopwords.words("english")), PorterStemmer(), CountVectorizer().build_analyzer()
    return lambda t: [porter.stem(x) for x in analyze(t) if x not in sw]


def wikipedia(q):
    """The first 5 Wikipedia search results for q, introductions only."""
    params = urllib.parse.urlencode({"action": "query", "generator": "search", "gsrsearch": q, "gsrlimit": K, "prop": "extracts",
                                     "exintro": 1, "explaintext": 1, "exlimit": K, "format": "json"})
    req = urllib.request.Request("https://en.wikipedia.org/w/api.php?" + params, headers={"User-Agent": "ir2-selfrag-demo/1.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        pages = json.load(r).get("query", {}).get("pages", {}).values()
    return [[p["title"], " ".join(p.get("extract", "").split()[:WORDS])] for p in sorted(pages, key=lambda p: p["index"])]


def main(args):
    import torch
    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder
    preprocess = preprocessor()
    index = {}
    for name in DATASETS:
        corpus = testbed.load(name)[0]
        texts = testbed.doc_texts(corpus)
        index[name] = {"ids": list(corpus), "text": dict(zip(corpus, texts)),
                       "docs": {d: [c["title"], c["text"][:SNIPPET]] for d, c in corpus.items()},
                       "body": {d: " ".join(c["text"].split()[:WORDS]) for d, c in corpus.items()},
                       "bm25": BM25Okapi([preprocess(t) for t in texts], k1=1.2, b=0.75)}
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=testbed.device())
    gpu = has_gpu()
    score = load_scorer() if gpu else None
    sr = SelfRAG(*load_model()) if gpu else None
    llama = load_model(LOCAL["llama2"]) if gpu and args.llama2 else None
    chat = None
    if os.environ.get("OPENAI_API_KEY") and importlib.util.find_spec("openai"):
        from openai import OpenAI
        chat = OpenAI()
    status = {"selfrag": gpu, "device": torch.cuda.get_device_name(0) if gpu else "CPU", "llama2": bool(llama),
              "chatgpt": args.openai_model if chat else None}

    def bm25_top(dataset, q, k):
        s = index[dataset]["bm25"].get_scores(preprocess(q))
        top = np.argsort(-s, kind="stable")[:k]
        return [index[dataset]["ids"][j] for j in top], s[top]

    def search(dataset, q, k):
        t = time.time()
        ids, s = bm25_top(dataset, q, k)
        t1 = time.time()
        c = ce.predict([[q, index[dataset]["text"][d]] for d in ids], batch_size=64, show_progress_bar=False)
        return {"bm25": [[d, float(x)] for d, x in zip(ids, s)], "ce": [float(x) for x in c],
                "docs": {d: index[dataset]["docs"][d] for d in ids}, "time": [t1 - t, time.time() - t1]}

    def selfrag(dataset, q, docs):
        t = time.time()
        return {"scores": score([(q, index[dataset]["text"][d]) for d in docs]), "time": time.time() - t}

    def timed(f):
        def run(**kw):
            t = time.time()
            return f(**kw) | {"time": time.time() - t}
        return run

    @timed
    def gen_start(q, corpus):
        if corpus == "wikipedia":
            passages = wikipedia(q)
        else:
            passages = [[index[corpus]["docs"][d][0], index[corpus]["body"][d]] for d in bm25_top(corpus, q, K)[0]]
        return {"passages": passages, "first": sr.first(q)}

    @timed
    def gen_off(q):
        return sr.off(q)

    @timed
    def gen_cand(q, passage):
        return sr.continuations(sr.head(q), [passage], 1)[0]

    @timed
    def gen_base(q, passages):
        out = {}
        if llama:
            out["llama2"] = dict(zip(("closed", "rag"), (answer({}, t) for t in baselines(*llama, q, passages))))
        if chat:
            out["chatgpt"] = {k: answer({}, ask_chatgpt(chat, args.openai_model, p)) for k, p in (("closed", base_prompt(q)), ("rag", base_prompt(q, passages)))}
        return out

    routes = {"/api/search": search}
    if gpu:
        routes |= {"/api/selfrag": selfrag, "/api/gen/start": gen_start, "/api/gen/off": gen_off, "/api/gen/cand": gen_cand, "/api/gen/base": gen_base}

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(HERE), **kw)

        def log_message(self, *a):
            pass

        def reply(self, obj, code=200):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/api/status":
                return self.reply(status)
            if self.path == "/":
                self.path = "/demo.html"
            super().do_GET()

        def do_POST(self):
            if self.path not in routes:
                return self.send_error(404)
            try:
                self.reply(routes[self.path](**json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            except Exception as e:
                self.reply({"error": f"{type(e).__name__}: {e}"}, 500)

    print(f"open http://localhost:{args.port}   Self-RAG: {status['device'] if gpu else 'off, no CUDA GPU'}"
          f"   Llama2: {'on' if llama else 'off'}   ChatGPT: {status['chatgpt'] or 'off'}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--llama2", action="store_true", help="also load Llama2 7B for the baselines (about 10 GB of GPU memory in all)")
    p.add_argument("--openai-model", default="gpt-3.5-turbo")
    main(p.parse_args())
