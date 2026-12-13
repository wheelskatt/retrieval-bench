# retrieval-bench

A small, reproducible harness for measuring retrieval models. One command loads
a fixed split, encodes every document in a stable order, ranks, and reports
recall, MRR, and nDCG with tie-breaking on document id.

Most retrieval numbers are hard to compare because splits move, seeds are
missing, and hardware decides the ranking order. This harness fixes the boring
parts: splits are JSON files, the RNG stream is derived from `--seed`, ties are
deterministic, and encoders implement one tiny interface so the scoring code is
shared.

## Install

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

Python 3.10+ and the standard library only. No dataset download is needed:
`--synthetic` builds a seeded topic-clustered split.

## Usage

Synthetic smoke run (192 docs, 40 queries):

```bash
retrieval-bench --synthetic --seed 0 --k 10
```

Score a split file you already have:

```bash
retrieval-bench --data splits/beir-scifact-dev.json --encoder hashing --k 100
```

Write the generated split for inspection or sharing:

```bash
retrieval-bench --synthetic --seed 7 --dump-split splits/synthetic-7.json
```

Split format, one JSON file:

```json
{"docs": [{"id": "d1", "text": "gated recurrence cell state"}],
 "examples": [{"query": "gated cell", "relevant": ["d1"]}]}
```

Output is a markdown table with a percentile bootstrap interval per metric.
`--resamples` sets the draw count (default 1000, seeded from `--seed`), and
`--json-out results/run.json` writes the same numbers as JSON for plotting:

```
| metric | mean | 95% CI |
| --- | --- | --- |
| recall@10 | 0.3250 | [0.2417, 0.4167] |
| mrr@10 | 0.2476 | [0.1692, 0.3435] |
| ndcg@10 | 0.2096 | [0.1530, 0.2776] |
```

Intervals describe query variance on this split only; they are not a test
between two encoders.

### Reference runs

Synthetic split, seed 0, 192 docs / 40 queries. Numbers are from
`--encoder hashing` at `--dim 256` and `--dim 1024`; they are a pipeline check,
not a benchmark of any model.

| encoder | k | recall@k | mrr@k | ndcg@k |
| --- | --- | --- | --- | --- |
| hashing, dim 256 | 10 | 0.3250 | 0.2476 | 0.2096 |
| hashing, dim 1024 | 5 | 0.1750 | 0.2342 | 0.1477 |

Replace the encoder column when you add a real model; keep the split and seed
identical when comparing rows.

## Encoders

`Encoders` live in `retrieval_bench/harness.py` and implement:

```python
class Encoder(Protocol):
    dim: int
    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...
```

Register a new one in `ENCODERS`, then select it with `--encoder`. Vectors are
compared with a dot product, so return L2-normalised rows for cosine ranking.

## Layout

```
retrieval_bench/
  data.py      split loading, validation, synthetic generator
  metrics.py   recall@k, mrr@k, ndcg@k (graded gains supported)
  harness.py   encoder interface, hashing baseline, CLI
  report/      bootstrap intervals, markdown and JSON rendering
```

## Limitations

- Standard library only: no PyTorch or FAISS, so large corpora rank with a
  Python loop. Fine to a few thousand documents, not to millions.
- The synthetic generator is token-level by construction; it measures whether
  the plumbing works, not semantic quality.
- Empty `relevant` lists abort the run (`metrics` raises) instead of being
  skipped. See the issue tracker.
- `ndcg@k` treats missing gains as 1.0 for ids listed as relevant, so a graded
  split must pass a `gains` mapping to be meaningful.

## Citing prior work

- Thakur, N., Reimers, N., Rücklé, A., Srivastava, A., Gurevych, I. *BEIR: A
  Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval
  Models.* NeurIPS Datasets and Benchmarks, 2021.
- Karpathy, A. *nanoGPT.* https://github.com/karpathy/nanoGPT, 2022. Layout and
  determinism conventions borrow from it.
- Karpukhin, V. et al. *Dense Passage Retrieval for Open-Domain Question
  Answering.* EMNLP, 2020.

## License

MIT, see `LICENSE`.
