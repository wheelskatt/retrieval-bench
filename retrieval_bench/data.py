"""Split loading, validation, and a deterministic synthetic generator.

A split is a single JSON file::

    {"docs": [{"id": "d1", "text": "..."}],
     "examples": [{"query": "...", "relevant": ["d1"]}]}

The synthetic generator produces the same shape so the harness can be
exercised end to end without downloading a dataset.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

DOC_LEN = 12
WORDS_PER_QUERY = 3


@dataclass(frozen=True)
class Example:
    query: str
    relevant: tuple[str, ...]


@dataclass(frozen=True)
class Split:
    docs: Mapping[str, str]
    examples: tuple[Example, ...]


def load_split(path: Path | str) -> Split:
    """Read a split file. Malformed JSON surfaces the decoder error as-is."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    docs = {entry["id"]: entry["text"] for entry in raw["docs"]}
    examples = tuple(
        Example(entry["query"], tuple(entry["relevant"])) for entry in raw["examples"]
    )
    return Split(docs=docs, examples=examples)


def validate(split: Split) -> None:
    """Reject splits whose examples point at documents that do not exist."""
    if not split.docs:
        raise ValueError("split has no documents")
    if not split.examples:
        raise ValueError("split has no examples")
    for number, example in enumerate(split.examples):
        unknown = [doc for doc in example.relevant if doc not in split.docs]
        if unknown:
            raise ValueError(f"example {number} references unknown docs: {unknown}")


def synthetic(
    seed: int = 0,
    docs_per_topic: int = 24,
    queries_per_topic: int = 5,
    relevant_per_query: int = 3,
    topics: int = 8,
) -> Split:
    """Build a topic-clustered split with a fixed RNG stream per seed."""
    rng = random.Random(seed)
    vocab = [tuple(topic) for topic in TOPIC_VOCAB]
    docs: dict[str, str] = {}
    examples: list[Example] = []
    for topic_id in range(topics):
        words = vocab[topic_id % len(vocab)]
        ids = []
        for doc_id in range(docs_per_topic):
            key = f"t{topic_id}-d{doc_id}"
            docs[key] = " ".join(rng.choices(words, k=DOC_LEN))
            ids.append(key)
        for query_id in range(queries_per_topic):
            query = " ".join(rng.choices(words, k=WORDS_PER_QUERY))
            relevant = tuple(rng.sample(ids, min(relevant_per_query, len(ids))))
            examples.append(Example(query, relevant))
    return Split(docs=docs, examples=tuple(examples))


def write_split(split: Split, path: Path | str) -> None:
    payload = {
        "docs": [{"id": doc_id, "text": text} for doc_id, text in split.docs.items()],
        "examples": [
            {"query": ex.query, "relevant": list(ex.relevant)} for ex in split.examples
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


TOPIC_VOCAB = (
    ("gated", "recurrence", "sequence", "state", "reset", "update", "cell", "stream"),
    ("diffusion", "denoise", "schedule", "noise", "sampler", "latent", "step", "variance"),
    ("retrieval", "dense", "index", "passage", "query", "recall", "rerank", "candidate"),
    ("sparse", "token", "lexical", "inverted", "posting", "stem", "term", "weight"),
    ("contrast", "batch", "temperature", "negative", "anchor", "margin", "triplet", "pair"),
    ("calibration", "score", "threshold", "logit", "sharpness", "reliability", "bin", "curve"),
    ("pruning", "sparsity", "mask", "budget", "layer", "head", "compress", "distill"),
    ("streaming", "window", "chunk", "cache", "prefix", "decode", "latency", "buffer"),
)
