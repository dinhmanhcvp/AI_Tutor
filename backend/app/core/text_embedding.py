"""Offline text embedding shared by the distillation exporter and the backend retriever."""

from __future__ import annotations

import hashlib
import math

from app.core.comment_triage import strip_vietnamese_diacritics

EMBEDDING_DIM = 512
EMBEDDING_NAME = "char-trigram-hash-v1"  # Stored with the index; readers must reject other names.


def embed_text(text: str) -> list[float]:
    """Return an L2-normalized hashed character-trigram vector.

    shortcut: lexical similarity only, replace with a sentence model when paraphrases must match.
    """
    folded = f"  {' '.join(strip_vietnamese_diacritics(text.lower()).split())}  "
    vector = [0.0] * EMBEDDING_DIM
    for start in range(len(folded) - 2):
        digest = hashlib.blake2b(folded[start : start + 3].encode("utf-8"), digest_size=4).digest()
        vector[int.from_bytes(digest, "big") % EMBEDDING_DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]
