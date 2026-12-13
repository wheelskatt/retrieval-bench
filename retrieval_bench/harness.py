"""Command line harness: encode a split, rank, score, print a table."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Callable, Protocol

from . import data, metrics, report

METRICS: dict[str, Callable[..., float]] = {
    "recall": metrics.recall_at_k,
    "mrr": metrics.mrr_at_k,
    "ndcg": metrics.ndcg_at_k,
}


class Encoder(Protocol):
    dim: int

    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...


def _tokens(text: str) -> list[str]:
    return text.lower().split()


def _l2(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vec))
    if norm == 0.0:
        return vec
    return [value / norm for value in vec]


class HashingEncoder:
    """Signed feature hashing over word unigrams and bigrams."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            tokens = _tokens(text)
            grams = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
            vec = [0.0] * self.dim
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                slot = int.from_bytes(digest[:4], "little") % self.dim
                vec[slot] += 1.0 if digest[4] & 1 else -1.0
            out.append(_l2(vec))
        return out


ENCODERS: dict[str, Callable[..., Encoder]] = {"hashing": HashingEncoder}


def build_encoder(name: str, dim: int) -> Encoder:
    try:
        factory = ENCODERS[name]
    except KeyError:
        raise SystemExit(f"unknown encoder {name!r}; choose from {sorted(ENCODERS)}") from None
    return factory(dim=dim)


def _rank(scores: Sequence[float], doc_ids: Sequence[str]) -> list[str]:
    order = sorted(range(len(doc_ids)), key=lambda i: (-scores[i], doc_ids[i]))
    return [doc_ids[i] for i in order]


def evaluate(split: data.Split, encoder: Encoder, k: int) -> list[dict[str, float]]:
    """Score every example; ties break on document id for determinism."""
    doc_ids = list(split.docs)
    doc_vectors = encoder.encode([split.docs[doc_id] for doc_id in doc_ids])
    query_vectors = encoder.encode([example.query for example in split.examples])
    rows: list[dict[str, float]] = []
    for example, query_vector in zip(split.examples, query_vectors):
        scores = [
            sum(a * b for a, b in zip(query_vector, doc_vector))
            for doc_vector in doc_vectors
        ]
        ranked = _rank(scores, doc_ids)
        rows.append(
            {name: func(ranked, example.relevant, k) for name, func in METRICS.items()}
        )
    return rows


def report_run(
    split: data.Split,
    rows: Sequence[dict[str, float]],
    k: int,
    seed: int,
    resamples: int,
    json_out: Path | None,
) -> str:
    """Summarise with bootstrap intervals and optionally persist the JSON."""
    summary = report.summarise(rows, resamples=resamples, seed=seed)
    if json_out is not None:
        payload = report.to_json(summary, k, len(rows), seed, resamples)
        Path(json_out).write_text(payload, encoding="utf-8")
    header = f"encoder split: {len(split.docs)} docs, {len(split.examples)} queries"
    return header + "\n\n" + report.render_markdown(summary, k, len(rows))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="retrieval-bench")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", help="split JSON file")
    source.add_argument("--synthetic", action="store_true", help="generate a split")
    parser.add_argument("--docs-per-topic", type=int, default=24)
    parser.add_argument("--encoder", default="hashing")
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dump-split", help="write the generated split here")
    parser.add_argument("--json-out", help="write the summary payload here")
    parser.add_argument(
        "--resamples",
        type=int,
        default=report.DEFAULT_RESAMPLES,
        help="bootstrap resamples for the confidence interval",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.data:
        split = data.load_split(args.data)
    else:
        split = data.synthetic(seed=args.seed, docs_per_topic=args.docs_per_topic)
    if args.dump_split:
        data.write_split(split, args.dump_split)
    data.validate(split)
    rows = evaluate(split, build_encoder(args.encoder, args.dim), args.k)
    json_out = Path(args.json_out) if args.json_out else None
    print(report_run(split, rows, args.k, args.seed, args.resamples, json_out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
