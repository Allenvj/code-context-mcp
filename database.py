import json
import os
import re
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import numpy as np

# Always store the DB alongside this file so VS Code / MCP clients find it regardless of working directory
DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "code_context.db")


class CodeContextDB:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                # 1. Tracks indexed files & SHA-256 hashes for incremental updates
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS indexed_files (
                        file_path TEXT PRIMARY KEY,
                        repo_root TEXT NOT NULL,
                        file_hash TEXT NOT NULL,
                        language TEXT NOT NULL,
                        status TEXT NOT NULL DEFAULT 'indexed',
                        error_msg TEXT,
                        last_indexed TEXT NOT NULL
                    );
                """)

                # 2. Stores structural code chunks, metadata, dependencies, and vector embeddings
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS chunks (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        file_path TEXT NOT NULL,
                        language TEXT NOT NULL,
                        chunk_type TEXT NOT NULL,
                        symbol_name TEXT NOT NULL,
                        parent_symbol TEXT,
                        start_line INTEGER NOT NULL,
                        end_line INTEGER NOT NULL,
                        code TEXT NOT NULL,
                        docstring TEXT,
                        imports_json TEXT NOT NULL DEFAULT '[]',
                        calls_json TEXT NOT NULL DEFAULT '[]',
                        embedding BLOB,
                        FOREIGN KEY (file_path) REFERENCES indexed_files(file_path) ON DELETE CASCADE
                    );
                """)

                # 3. SQLite FTS5 index for fast keyword search
                conn.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        symbol_name,
                        file_path,
                        code,
                        docstring
                    );
                """)

                # 4. Reusable codebase knowledge notes across sessions
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS knowledge_notes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        topic TEXT NOT NULL,
                        note TEXT NOT NULL,
                        related_file TEXT,
                        tags TEXT,
                        updated_at TEXT NOT NULL
                    );
                """)
        except sqlite3.Error as e:
            raise RuntimeError(f"Database initialization failed: {e}") from e

    # -------------------- FILE & SYNC MANAGEMENT --------------------

    def get_file_record(self, file_path: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM indexed_files WHERE file_path = ?", (file_path,)
            ).fetchone()
            return dict(row) if row else None

    def upsert_file_record(
        self,
        file_path: str,
        repo_root: str,
        file_hash: str,
        language: str,
        status: str = "indexed",
        error_msg: Optional[str] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO indexed_files (file_path, repo_root, file_hash, language, status, error_msg, last_indexed)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    repo_root = excluded.repo_root,
                    file_hash = excluded.file_hash,
                    language = excluded.language,
                    status = excluded.status,
                    error_msg = excluded.error_msg,
                    last_indexed = excluded.last_indexed;
                """,
                (file_path, repo_root, file_hash, language, status, error_msg, now),
            )

    def get_repo_files(self, repo_root: str) -> List[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_path FROM indexed_files WHERE repo_root = ?", (repo_root,)
            ).fetchall()
            return [r["file_path"] for r in rows]

    def delete_file_chunks(self, file_path: str) -> None:
        with self._connect() as conn:
            chunk_ids = [
                r["id"]
                for r in conn.execute("SELECT id FROM chunks WHERE file_path = ?", (file_path,)).fetchall()
            ]
            for cid in chunk_ids:
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            conn.execute("DELETE FROM chunks WHERE file_path = ?", (file_path,))

    def delete_file_completely(self, file_path: str) -> None:
        self.delete_file_chunks(file_path)
        with self._connect() as conn:
            conn.execute("DELETE FROM indexed_files WHERE file_path = ?", (file_path,))

    # -------------------- CHUNKS & EMBEDDINGS --------------------

    def insert_chunk(
        self,
        file_path: str,
        language: str,
        chunk_type: str,
        symbol_name: str,
        parent_symbol: Optional[str],
        start_line: int,
        end_line: int,
        code: str,
        docstring: str,
        imports: List[str],
        calls: List[str],
        embedding: Optional[np.ndarray],
    ) -> int:
        emb_blob = embedding.astype(np.float32).tobytes() if embedding is not None else None
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO chunks (
                    file_path, language, chunk_type, symbol_name, parent_symbol,
                    start_line, end_line, code, docstring, imports_json, calls_json, embedding
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    file_path,
                    language,
                    chunk_type,
                    symbol_name,
                    parent_symbol,
                    start_line,
                    end_line,
                    code,
                    docstring,
                    json.dumps(imports),
                    json.dumps(calls),
                    emb_blob,
                ),
            )
            chunk_id = cursor.lastrowid
            conn.execute(
                """
                INSERT INTO chunks_fts (chunk_id, symbol_name, file_path, code, docstring)
                VALUES (?, ?, ?, ?, ?);
                """,
                (chunk_id, symbol_name, file_path, code, docstring or ""),
            )
            return chunk_id

    def get_all_chunks_for_vector_search(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM chunks WHERE embedding IS NOT NULL").fetchall()
            results = []
            for r in rows:
                item = dict(r)
                item["embedding"] = np.frombuffer(r["embedding"], dtype=np.float32)
                results.append(item)
            return results

    def keyword_search_fts(self, query: str, limit: int = 25) -> List[Dict[str, Any]]:
        # Extract clean tokens so punctuation like (), ., : never causes FTS5 syntax errors
        tokens = re.findall(r"[A-Za-z0-9_]+", query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens)
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT c.*, bm25(chunks_fts) AS bm25_score
                    FROM chunks_fts
                    JOIN chunks c ON c.id = chunks_fts.chunk_id
                    WHERE chunks_fts MATCH ?
                    ORDER BY bm25_score ASC
                    LIMIT ?;
                    """,
                    (fts_query, limit),
                ).fetchall()
                return [dict(r) for r in rows]
        except sqlite3.Error:
            return []

    def get_chunk_by_id(self, chunk_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
            if not row:
                return None
            data = dict(row)
            data.pop("embedding", None)
            data["imports"] = json.loads(data.pop("imports_json", "[]"))
            data["calls"] = json.loads(data.pop("calls_json", "[]"))
            return data

    # -------------------- RELATIONSHIPS & DEPENDENCIES --------------------

    def get_related_chunks(self, chunk_id: int) -> Dict[str, Any]:
        target = self.get_chunk_by_id(chunk_id)
        if not target:
            return {"error": f"Chunk ID {chunk_id} not found."}

        symbol = target["symbol_name"]
        calls = set(target["calls"])
        file_path = target["file_path"]

        with self._connect() as conn:
            # 1. Sibling symbols in the same file
            siblings = conn.execute(
                """
                SELECT id, symbol_name, chunk_type, start_line, end_line
                FROM chunks WHERE file_path = ? AND id != ?
                """,
                (file_path, chunk_id),
            ).fetchall()

            # 2. Outgoing dependencies: chunks defining functions/classes called by this chunk
            callees = []
            if calls:
                placeholders = ",".join("?" for _ in calls)
                callees = conn.execute(
                    f"""
                    SELECT id, symbol_name, chunk_type, file_path, start_line, end_line
                    FROM chunks WHERE symbol_name IN ({placeholders}) AND id != ?
                    """,
                    (*calls, chunk_id),
                ).fetchall()

            # 3. Incoming references: other chunks that call this symbol
            callers = []
            if symbol and symbol != "<module>":
                callers = conn.execute(
                    """
                    SELECT id, symbol_name, chunk_type, file_path, start_line, end_line
                    FROM chunks WHERE calls_json LIKE ? AND id != ?
                    """,
                    (f'%"{symbol}"%', chunk_id),
                ).fetchall()

        return {
            "target": {
                "id": target["id"],
                "symbol_name": symbol,
                "chunk_type": target["chunk_type"],
                "file_path": file_path,
                "imports": target["imports"],
                "calls": target["calls"],
            },
            "same_file_symbols": [dict(r) for r in siblings],
            "calls_definitions": [dict(r) for r in callees],
            "referenced_by": [dict(r) for r in callers],
        }

    # -------------------- REUSABLE KNOWLEDGE NOTES --------------------

    def save_note(
        self, topic: str, note: str, related_file: Optional[str] = None, tags: Optional[str] = None
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            # Update existing note if the topic matches closely, allowing knowledge to improve over time
            existing = conn.execute(
                "SELECT id FROM knowledge_notes WHERE LOWER(topic) = LOWER(?)", (topic.strip(),)
            ).fetchone()
            if existing:
                conn.execute(
                    """
                    UPDATE knowledge_notes
                    SET note = ?, related_file = COALESCE(?, related_file),
                        tags = COALESCE(?, tags), updated_at = ?
                    WHERE id = ?;
                    """,
                    (note, related_file, tags, now, existing["id"]),
                )
                return existing["id"]

            cursor = conn.execute(
                """
                INSERT INTO knowledge_notes (topic, note, related_file, tags, updated_at)
                VALUES (?, ?, ?, ?, ?);
                """,
                (topic.strip(), note, related_file, tags, now),
            )
            return cursor.lastrowid

    def search_notes(self, query: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if not query or not query.strip():
                rows = conn.execute(
                    "SELECT * FROM knowledge_notes ORDER BY updated_at DESC LIMIT 25"
                ).fetchall()
            else:
                pattern = f"%{query.strip()}%"
                rows = conn.execute(
                    """
                    SELECT * FROM knowledge_notes
                    WHERE topic LIKE ? OR note LIKE ? OR tags LIKE ? OR related_file LIKE ?
                    ORDER BY updated_at DESC LIMIT 25;
                    """,
                    (pattern, pattern, pattern, pattern),
                ).fetchall()
            return [dict(r) for r in rows]

    # -------------------- VISIBILITY & STATUS --------------------

    def get_status(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total_files = conn.execute(
                "SELECT COUNT(*) AS c FROM indexed_files WHERE status = 'indexed'"
            ).fetchone()["c"]
            failed_files = conn.execute(
                "SELECT file_path, error_msg FROM indexed_files WHERE status != 'indexed'"
            ).fetchall()
            total_chunks = conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
            total_notes = conn.execute("SELECT COUNT(*) AS c FROM knowledge_notes").fetchone()["c"]
            lang_rows = conn.execute(
                "SELECT language, COUNT(*) AS count FROM chunks GROUP BY language"
            ).fetchall()
            last_run = conn.execute(
                "SELECT MAX(last_indexed) AS ts FROM indexed_files"
            ).fetchone()["ts"]

            return {
                "database_path": self.db_path,
                "indexed_files_count": total_files,
                "total_code_chunks": total_chunks,
                "stored_knowledge_notes": total_notes,
                "chunks_by_language": {r["language"]: r["count"] for r in lang_rows},
                "last_indexed_at": last_run,
                "errors": [dict(r) for r in failed_files],
            }