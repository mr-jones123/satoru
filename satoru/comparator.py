"""Non-generative Qwen3 comparator and embedder on MLX: last-token embeddings for semantic retrieval and entity
deduplication, plus a 3-row sliced LM head (same / changed / other) for zero-generation fact comparison."""

import math
import struct
from dataclasses import dataclass
from typing import Protocol

DEFAULT_MODEL = "mlx-community/Qwen3-0.6B-8bit"
COMPARE_LABELS = ("same", "changed", "other")

COMPARE_SYSTEM_PROMPT = (
    "You compare a stored memory fact against a candidate claim from a coding session.\n"
    "Classify the relationship as exactly one word:\n"
    "- same: same entity, same attribute, and same value.\n"
    "- changed: same entity and same attribute, but a DIFFERENT value (replaces/contradicts the stored fact).\n"
    "- other: a different attribute or unrelated fact (does not replace the stored fact).\n"
    "Reply with one word only: same, changed, or other."
)

EMBED_QUERY_INSTRUCT = "Retrieve stored entities, facts, and rules relevant to this coding session query."
EMBED_DOC_INSTRUCT = "Represent this stored entity, fact, or rule for semantic retrieval and deduplication."


@dataclass(frozen=True)
class ComparisonScore:
    """Calibrated probabilities from the 3-row sliced LM head."""

    same: float
    changed: float
    other: float

    @property
    def label(self) -> str:
        if self.same >= self.changed and self.same >= self.other:
            return "same"
        return "changed" if self.changed >= self.other else "other"

    def as_dict(self) -> dict[str, float]:
        return {"same": self.same, "changed": self.changed, "other": self.other}


class Comparator(Protocol):
    model_id: str

    def embed(self, texts: list[str], *, instruction: str = "") -> list[list[float]]: ...

    def compare(self, pairs: list[tuple[str, str]]) -> list[ComparisonScore]: ...


def pack_vector(vec: list[float]) -> bytes:
    """Pack a float vector as compact little-endian float32 bytes for SQLite BLOB storage."""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class MlxQwenComparator:
    """Qwen3-0.6B on MLX with no generation: last-token embeddings + a 3-row sliced LM head."""

    def __init__(self, model_id: str = DEFAULT_MODEL) -> None:
        self.model_id = model_id
        self._model = None
        self._tokenizer = None
        self._sliced_head = None

    def load(self) -> None:
        """Load the MLX model and slice the 3 label rows from its LM head (or tied embed_tokens)."""
        if self._model is not None:
            return
        try:
            import mlx.core as mx
            import mlx.nn as nn
            from mlx_lm import load as mlx_load
        except ImportError as err:
            raise RuntimeError(
                "MLX runtime not installed: install with `uv pip install mlx-lm` (Apple Silicon Mac)."
            ) from err

        model, tokenizer = mlx_load(self.model_id)
        label_ids: list[int] = []
        for label in COMPARE_LABELS:
            ids = tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1:
                raise RuntimeError(f"label {label!r} is not a single token in {self.model_id}: {ids}")
            label_ids.append(ids[0])

        head = getattr(model, "lm_head", None)
        if head is None:
            head = model.model.embed_tokens
        idx = mx.array(label_ids, dtype=mx.int32)
        if isinstance(head, (nn.QuantizedLinear, nn.QuantizedEmbedding)):
            rows = mx.dequantize(
                head.weight[idx],
                head.scales[idx],
                head.biases[idx] if head.biases is not None else None,
                head.group_size,
                head.bits,
            )
        else:
            rows = head.weight[idx]
        rows = rows.astype(mx.float32)
        mx.eval(rows)

        self._model = model
        self._tokenizer = tokenizer
        self._sliced_head = rows

    def _encode_compare(self, stored: str, claim: str) -> list[int]:
        messages = [
            {"role": "system", "content": COMPARE_SYSTEM_PROMPT},
            {"role": "user", "content": f"Stored fact: {stored}\nCandidate claim: {claim}\nRelation:"},
        ]
        try:
            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self._tokenizer.encode(text, add_special_tokens=False)

    def embed(self, texts: list[str], *, instruction: str = "") -> list[list[float]]:
        if not texts:
            return []
        self.load()
        import mlx.core as mx

        vectors: list[list[float]] = []
        for text in texts:
            prompt = f"Instruct: {instruction}\nQuery: {text}" if instruction else text
            ids = self._tokenizer.encode(prompt, add_special_tokens=True)
            if not ids:
                ids = [0]
            arr = mx.array([ids], dtype=mx.int32)
            hidden = self._model.model(arr)[:, -1, :].astype(mx.float32)[0]
            mx.eval(hidden)
            vectors.append(normalize(hidden.tolist()))
        return vectors

    def compare(self, pairs: list[tuple[str, str]]) -> list[ComparisonScore]:
        if not pairs:
            return []
        self.load()
        import mlx.core as mx

        scores: list[ComparisonScore] = []
        for stored, claim in pairs:
            ids = self._encode_compare(stored, claim)
            arr = mx.array([ids], dtype=mx.int32)
            hidden = self._model.model(arr)[:, -1, :].astype(mx.float32)
            probs = mx.softmax(hidden @ self._sliced_head.T, axis=-1)[0]
            mx.eval(probs)
            same, changed, other = probs.tolist()
            scores.append(ComparisonScore(same=same, changed=changed, other=other))
        return scores
