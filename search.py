import contextlib
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from database import CodeContextDB

# Keep model download/progress output off stdout (stdout is reserved for MCP JSON-RPC)
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")


class Embedder:
    """Lazy-loaded local ONNX embedder using FastEmbed."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding

                with contextlib.redirect_stdout(sys.stderr):
                    self._model = TextEmbedding(model_name=self.model_name)
            except Exception as e:
                raise RuntimeError(f"Failed to load embedding model '{self.model_name}': {e}") from e
        return self._model

    def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        if not texts:
            return []
        try:
            model = self._load_model()
            with contextlib.redirect_stdout(sys.stderr):
                vectors = list(model.embed(texts))
            return [np.asarray(v, dtype=np.float32) for v in vectors]
        except Exception as e:
            raise RuntimeError(f"Embedding generation failed: {e}") from e

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


class HybridSearcher:
    """Performs semantic, keyword (FTS5), and Reciprocal Rank Fusion hybrid code search."""

    def __init__(self, db: CodeContextDB, embedder: Embedder):
        self.db = db
        self.embedder = embedder

    def _semantic_search(self, query: str, limit: int = 30) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        try:
            query_vec = self.embedder.embed_query(query)
        except Exception as e:
            return [], f"Semantic search unavailable ({e}); fell back to keyword search."

        chunks = self.db.get_all_chunks_for_vector_search()
        if not chunks:
            return [], None

        q_norm = float(np.linalg.norm(query_vec)) + 1e-10
        scored: List[Tuple[float, Dict[str, Any]]] = []

        for chunk in chunks:
            emb = chunk["embedding"]
            if emb is None or emb.shape != query_vec.shape:
                continue
            c_norm = float(np.linalg.norm(emb)) + 1e-10
            sim = float(np.dot(query_vec, emb) / (q_norm * c_norm))
            item = dict(chunk)
            item.pop("embedding", None)
            item["semantic_score"] = round(sim, 4)
            scored.append((sim, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]], None

    def _format_result(self, row: Dict[str, Any], score: float, sources: List[str]) -> Dict[str, Any]:
        code_lines = row["code"].splitlines()
        preview = "\n".join(code_lines[:15])
        if len(code_lines) > 15:
            preview += f"\n... ({len(code_lines) - 15} more lines; use get_code_chunk for full source)"

        return {
            "chunk_id": row["id"],
            "symbol_name": row["symbol_name"],
            "parent_symbol": row.get("parent_symbol"),
            "chunk_type": row["chunk_type"],
            "language": row["language"],
            "file_path": row["file_path"],
            "start_line": row["start_line"],
            "end_line": row["end_line"],
            "docstring": row.get("docstring") or "",
            "imports": json.loads(row.get("imports_json", "[]")),
            "calls": json.loads(row.get("calls_json", "[]")),
            "relevance_score": round(score, 5),
            "matched_by": sources,
            "code_preview": preview,
        }

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not query or not query.strip():
            return {"error": "Search query cannot be empty.", "results": []}

        mode = mode.lower().strip()
        if mode not in {"hybrid", "semantic", "keyword"}:
            return {"error": f"Invalid search mode '{mode}'. Use 'hybrid', 'semantic', or 'keyword'.", "results": []}

        warnings: List[str] = []
        pool_size = max(top_k * 5, 25)

        sem_results: List[Dict[str, Any]] = []
        kw_results: List[Dict[str, Any]] = []

        if mode in {"hybrid", "semantic"}:
            sem_results, sem_warning = self._semantic_search(query, limit=pool_size)
            if sem_warning:
                warnings.append(sem_warning)

        if mode in {"hybrid", "keyword"} or (mode == "semantic" and not sem_results and warnings):
            kw_results = self.db.keyword_search_fts(query, limit=pool_size)

        # Combine results with Reciprocal Rank Fusion (RRF)
        rrf_k = 60
        combined: Dict[int, Dict[str, Any]] = {}

        if mode == "semantic" and sem_results:
            for item in sem_results:
                cid = item["id"]
                combined[cid] = {
                    "row": item,
                    "score": item["semantic_score"],
                    "sources": ["semantic"],
                }
        elif mode == "keyword":
            for rank, item in enumerate(kw_results, start=1):
                cid = item["id"]
                combined[cid] = {
                    "row": item,
                    "score": 1.0 / (rrf_k + rank),
                    "sources": ["keyword"],
                }
        else:
            # Hybrid RRF: fuse semantic ranks + keyword ranks
            for rank, item in enumerate(sem_results, start=1):
                cid = item["id"]
                combined[cid] = {
                    "row": item,
                    "score": 1.0 / (rrf_k + rank),
                    "sources": ["semantic"],
                }
            for rank, item in enumerate(kw_results, start=1):
                cid = item["id"]
                rrf_add = 1.0 / (rrf_k + rank)
                if cid in combined:
                    combined[cid]["score"] += rrf_add
                    combined[cid]["sources"].append("keyword")
                else:
                    combined[cid] = {
                        "row": item,
                        "score": rrf_add,
                        "sources": ["keyword"],
                    }

        ranked = sorted(combined.values(), key=lambda x: x["score"], reverse=True)

        if language:
            lang_lower = language.lower().strip()
            ranked = [r for r in ranked if r["row"]["language"].lower() == lang_lower]

        formatted = [
            self._format_result(entry["row"], entry["score"], entry["sources"])
            for entry in ranked[:top_k]
        ]

        return {
            "query": query,
            "mode": mode,
            "total_matches": len(formatted),
            "warnings": warnings,
            "results": formatted,
        }