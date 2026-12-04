import numpy as np, re
from lda import LDA

docs = ["team wins match goal league score play season",
        "match goal goal team play league win",
        "election vote policy government senate law debate",
        "government policy vote law senate election",
        "stock market shares price investors trading fund",
        "market price trading shares stock investors",
        "goal league season play team match win",
        "senate debate law policy vote government election"]
toks = [d.split() for d in docs]
vocab = sorted(set(w for t in toks for w in t))
idx = {w: i for i, w in enumerate(vocab)}
X = [[idx[w] for w in t] for t in toks]

m = LDA(3, seed=0).fit(X, len(vocab), iters=200)
print("top words per topic (200 Gibbs iterations):")
for t, ws in enumerate(m.top_words(vocab, 6)):
    print(f"  topic {t}: {ws}")
print("doc -> dominant topic:", np.argmax(m.theta, 1).tolist())
for it in (0, 1, 5, 20, 200):
    mm = LDA(3, seed=0).fit(X, len(vocab), iters=it)
    print(f"perplexity after {it:>3} iters: {mm.perplexity(X):.2f}")
