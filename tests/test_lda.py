import numpy as np, pytest
from lda import LDA

def corpus():
    docs = ["cat dog pet", "dog cat animal pet", "stock market price", "market fund price stock", "cat pet animal", "stock price fund"]
    vocab = sorted(set(w for d in docs for w in d.split()))
    idx = {w: i for i, w in enumerate(vocab)}
    return [[idx[w] for w in d.split()] for d in docs], vocab

def test_invalid_params():
    with pytest.raises(ValueError):
        LDA(0)
    with pytest.raises(ValueError):
        LDA(2, alpha=0)

def test_phi_theta_are_distributions():
    X, vocab = corpus()
    m = LDA(2, seed=1).fit(X, len(vocab), iters=30)
    assert np.allclose(m.phi.sum(1), 1) and np.allclose(m.theta.sum(1), 1)

def test_recovers_topics():
    X, vocab = corpus()
    m = LDA(2, seed=0).fit(X, len(vocab), iters=300)
    tops = [set(ws[:3]) for ws in m.top_words(vocab, 3)]
    animal = {"cat", "dog", "pet", "animal"}; finance = {"stock", "market", "price", "fund"}
    for top in tops:
        assert len(top & animal) >= 2 or len(top & finance) >= 2

def test_perplexity_decreases():
    X, vocab = corpus()
    p1 = LDA(2, seed=0).fit(X, len(vocab), iters=1).perplexity(X)
    p300 = LDA(2, seed=0).fit(X, len(vocab), iters=300).perplexity(X)
    assert p300 < p1

def test_perplexity_converges_by_20_iters():
    X, vocab = corpus()
    p20 = LDA(2, seed=0).fit(X, len(vocab), iters=20).perplexity(X)
    p300 = LDA(2, seed=0).fit(X, len(vocab), iters=300).perplexity(X)
    assert p300 == pytest.approx(p20)   # tiny corpus: sampler converges fast, documented in README

def test_counts_conserved():
    X, vocab = corpus()
    m = LDA(2, seed=2).fit(X, len(vocab), iters=10)
    total = sum(len(d) for d in X)
    assert m.nk.sum() == total and m.ndk.sum() == total and m.nkw.sum() == total
