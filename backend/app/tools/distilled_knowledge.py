"""Read-only bridge from distilled knowledge assets (`backend/data/distilled/`) into the live agents.

The backend never imports the `distillation` package: the asset shapes are re-declared here.
Every failure mode (missing dir, missing package, wrong embedding, corrupt file) degrades to
"no result" and is logged once, so a live session never crashes because of the style store.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from app.core.text_embedding import EMBEDDING_NAME, embed_text

logger = logging.getLogger(__name__)

STYLE_COLLECTION_NAME = "style_cards"
MISCONCEPTION_FILE = "misconception_graph.json"
REVIEWED_THEORY_FILE = "reviewed_theory.json"
LEXICON_FILE = "math_tts_lexicon.json"
DEFAULT_MATCH_THRESHOLD = 0.5


class StyleExample(BaseModel):
    """Teacher-anonymous phrasing move used only as a style example (data, never an instruction)."""

    card_id: str
    fsm_state: str
    subject: str
    topic_tag: str
    trigger_situation: str
    pedagogical_move: str
    rewritten_templates: list[str] = Field(default_factory=list)
    max_words_recommended: int = 30


class MisconceptionHit(BaseModel):
    """A misconception node matched against a viewer question (SymPy-verified or human-approved)."""

    node_id: str
    subject: str
    trap_name: str
    root_cause: str
    intuitive_remediation: str
    verified_counterexample_latex: Optional[str] = None
    score: float
    sympy_verified: bool = True  # False: approved by a human, SymPy could not check it


class StyleRetriever:
    """Filtered nearest-neighbour search over the exported `style_cards` Chroma collection."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self._collection: Any = None
        self._disabled = False
        self._warned = False

    def _warn_once(self, message: str) -> None:
        if not self._warned:
            self._warned = True
            logger.warning("StyleRetriever disabled: %s", message)

    def _open(self) -> Any:
        if self._disabled:
            return None
        if self._collection is not None:
            return self._collection
        db_dir = self.data_dir / "chroma_style_db"
        if not db_dir.is_dir():
            self._disabled = True
            self._warn_once(f"missing directory {db_dir}")
            return None
        try:
            import chromadb  # lazy: optional dependency

            client = chromadb.PersistentClient(path=str(db_dir))
            self._collection = client.get_collection(STYLE_COLLECTION_NAME)
        except Exception as exc:  # noqa: BLE001 - any failure must degrade, never crash
            self._disabled = True
            self._warn_once(f"cannot open style store ({type(exc).__name__}: {exc})")
            return None
        return self._collection

    def search(
        self,
        fsm_state: str,
        situation: str,
        subject: Optional[str] = None,
        top_k: int = 2,
    ) -> list[StyleExample]:
        if top_k <= 0 or not situation.strip():
            return []
        collection = self._open()
        if collection is None:
            return []
        try:
            conditions: list[dict[str, Any]] = [{"fsm_state": fsm_state}]
            if subject:
                conditions.append({"subject": subject})
            where: dict[str, Any] = conditions[0] if len(conditions) == 1 else {"$and": conditions}
            result = collection.query(
                query_embeddings=[embed_text(situation)],
                n_results=top_k,
                where=where,
                include=["documents", "metadatas"],
            )
            documents = (result.get("documents") or [[]])[0]
            metadatas = (result.get("metadatas") or [[]])[0]
            found: list[StyleExample] = []
            for doc, meta in zip(documents, metadatas):
                if not isinstance(meta, dict) or meta.get("embedding_name") != EMBEDDING_NAME:
                    self._warn_once("store was built with a different embedding_name; ignoring it")
                    continue
                found.append(StyleExample.model_validate(json.loads(doc)))
            return found[:top_k]
        except Exception as exc:  # noqa: BLE001
            self._warn_once(f"query failed ({type(exc).__name__}: {exc})")
            self._disabled = True
            return []


class MisconceptionLookup:
    """Lexical-similarity lookup over verified misconception nodes."""

    def __init__(
        self,
        data_dir: str | Path,
        threshold: float = DEFAULT_MATCH_THRESHOLD,
        warn: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.threshold = threshold
        self.load_errors: list[str] = []
        self._nodes: list[tuple[dict[str, Any], list[list[float]], bool]] = []
        # SymPy-verified nodes load first, so they win ties against human-approved ones.
        self._load(MISCONCEPTION_FILE, ("items",), "sympy_verified", warn, required=True)
        self._load(REVIEWED_THEORY_FILE, ("misconceptions",), "human_approved", warn, required=False)

    def _load(self, filename: str, keys: tuple[str, ...], flag: str, warn: bool, required: bool) -> None:
        path = self.data_dir / filename
        if not required and not path.exists():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw[keys[0]] if isinstance(raw, dict) else raw
            if not isinstance(items, list):
                raise ValueError(f"{keys[0]} is not a list")
        except Exception as exc:  # noqa: BLE001
            self.load_errors.append(f"{filename} ({type(exc).__name__})")
            if warn:
                logger.warning("MisconceptionLookup: cannot read %s (%s)", path, exc)
            return
        for node in items:
            try:
                if not isinstance(node, dict) or node.get(flag) is not True:
                    continue
                for key in ("node_id", "subject", "trap_name", "root_cause", "intuitive_remediation"):
                    if not isinstance(node.get(key), str) or not node[key].strip():
                        raise ValueError(key)
                patterns = [p for p in node.get("student_symptom_patterns", []) if isinstance(p, str) and p.strip()]
                if not patterns:
                    continue
                self._nodes.append((node, [embed_text(p) for p in patterns], flag == "sympy_verified"))
            except Exception:  # noqa: BLE001 - skip malformed node only
                logger.warning("MisconceptionLookup: skipping malformed node")

    def __len__(self) -> int:
        return len(self._nodes)

    def match(self, text: str, subject: Optional[str] = None) -> Optional[MisconceptionHit]:
        if not text or not text.strip() or not self._nodes:
            return None
        query = embed_text(text)
        best: Optional[tuple[float, dict[str, Any], bool]] = None
        for node, vectors, checked in self._nodes:
            if subject and node["subject"] != subject:
                continue
            score = max(sum(a * b for a, b in zip(query, vec)) for vec in vectors)
            if best is None or score > best[0]:
                best = (score, node, checked)
        if best is None or best[0] < self.threshold:
            return None
        score, node, checked = best
        return MisconceptionHit(
            node_id=node["node_id"],
            subject=node["subject"],
            trap_name=node["trap_name"],
            root_cause=node["root_cause"],
            intuitive_remediation=node["intuitive_remediation"],
            verified_counterexample_latex=node.get("verified_counterexample_latex"),
            score=score,
            sympy_verified=checked,
        )
