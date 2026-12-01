"""Live demo: any new query ranked on the spot by BM25, ce and Self-RAG, in demo.html. From the testbed root:
python pairs/19-self-rag/live.py [--port 8000]      then open http://localhost:8000
Self-RAG needs a CUDA GPU (on Colab, open the port with google.colab.output.serve_kernel_port_as_window(8000));
without one, BM25 and ce still run live."""
import argparse, json, time
from http.server import HTTPServer, SimpleHTTPRequestHandler
import numpy as np
from method import HERE, DATASETS, load_scorer, testbed
from demo import SNIPPET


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
                       "bm25": BM25Okapi([preprocess(t) for t in texts], k1=1.2, b=0.75)}
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=testbed.device())
    gpu = has_gpu()
    score = load_scorer() if gpu else None
    status = {"selfrag": gpu, "device": torch.cuda.get_device_name(0) if gpu else "CPU"}

    def search(dataset, q, k):
        ix, t = index[dataset], time.time()
        s = ix["bm25"].get_scores(preprocess(q))
        top = np.argsort(-s, kind="stable")[:k]
        ids = [ix["ids"][j] for j in top]
        t1 = time.time()
        c = ce.predict([[q, ix["text"][d]] for d in ids], batch_size=64, show_progress_bar=False)
        return {"bm25": [[d, float(s[j])] for d, j in zip(ids, top)], "ce": [float(x) for x in c],
                "docs": {d: ix["docs"][d] for d in ids}, "time": [t1 - t, time.time() - t1]}

    def selfrag(dataset, q, docs):
        t = time.time()
        return {"scores": score([(q, index[dataset]["text"][d]) for d in docs]), "time": time.time() - t}

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(HERE), **kw)

        def log_message(self, *a):
            pass

        def reply(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200)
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
            route = {"/api/search": search, "/api/selfrag": selfrag if score else None}.get(self.path)
            if not route:
                return self.send_error(404)
            self.reply(route(**json.loads(self.rfile.read(int(self.headers["Content-Length"])))))

    print(f"open http://localhost:{args.port}   Self-RAG: {status['device'] if gpu else 'off, no CUDA GPU'}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    main(p.parse_args())
