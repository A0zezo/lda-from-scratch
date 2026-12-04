# lda-from-scratch

Latent Dirichlet Allocation with collapsed Gibbs sampling in numpy: topic-word (phi) and doc-topic (theta) distributions, top words per topic, and perplexity.

## Real output (python demo.py, 8 short documents about sports, politics and markets)

```
top words per topic (200 Gibbs iterations):
  topic 0: ['goal', 'league', 'play', 'match', 'team', 'season']
  topic 1: ['investors', 'market', 'price', 'shares', 'stock', 'trading']
  topic 2: ['election', 'government', 'law', 'policy', 'senate', 'vote']
doc -> dominant topic: [0, 0, 2, 2, 1, 1, 0, 2]
perplexity after   0 iters: 20.94
perplexity after   1 iters: 15.74
perplexity after   5 iters: 10.88
perplexity after  20 iters: 9.84
perplexity after 200 iters: 7.70
```

The three recovered topics are exactly the three planted themes, and all 8 documents get the right dominant topic.

## Honest limits

- 8 toy documents with disjoint vocabularies. Real corpora need more iterations, more topics and hyperparameter tuning.
- Perplexity here is in-sample (computed on the training docs with their fitted theta), so it understates held-out perplexity. On a second tiny test corpus the sampler was observed to fully converge by about 20 iterations; small corpora behave like that.
- Gibbs sampling is O(docs x words x iterations) in Python; production LDA uses variational or online methods.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 6 tests
```
