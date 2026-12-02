import os
from typing import Any, Dict, List

from database import CodeContextDB
from parser import CodeChunk, compute_file_hash, parse_file, scan_repository
from search import Embedder


def _build_embedding_text(chunk: CodeChunk) -> str:
    """Create a rich text representation of a code chunk for semantic embedding."""
    parent_info = f" in {chunk.parent_symbol}" if chunk.parent_symbol else ""
    header = f"{chunk.language} {chunk.chunk_type} {chunk.symbol_name}{parent_info}"
    file_name = os.path.basename(chunk.file_path)
    doc = f"\nDocstring: {chunk.docstring}" if chunk.docstring else ""
    calls = f"\nCalls: {', '.join(chunk.calls[:20])}" if chunk.calls else ""
    # Truncate very long chunks so embeddings stay focused on the core logic
    snippet = chunk.code[:2000]
    return f"{header}\nFile: {file_name}{doc}{calls}\nCode:\n{snippet}"


class RepositoryIndexer:
    """Indexes and incrementally synchronizes a local source-code repository."""

    def __init__(self, db: CodeContextDB, embedder: Embedder):
        self.db = db
        self.embedder = embedder

    def index_repository(self, repo_path: str, force_reindex: bool = False) -> Dict[str, Any]:
        if not repo_path or not os.path.exists(repo_path):
            return {"status": "error", "error": f"Repository path does not exist: {repo_path}"}
        if not os.path.isdir(repo_path):
            return {"status": "error", "error": f"Path is not a directory: {repo_path}"}

        abs_repo = os.path.abspath(repo_path)
        supported_files, unsupported_files = scan_repository(abs_repo)
        current_file_set = {fp for fp, _ in supported_files}

        # 1. Remove deleted files from the database to stay synchronized
        previously_indexed = self.db.get_repo_files(abs_repo)
        removed_count = 0
        for old_path in previously_indexed:
            if old_path not in current_file_set:
                self.db.delete_file_completely(old_path)
                removed_count += 1

        files_indexed = 0
        files_skipped_unchanged = 0
        chunks_created = 0
        errors: List[Dict[str, str]] = []
        warnings: List[str] = []

        # 2. Index new or modified files only
        for file_path, language in supported_files:
            try:
                file_hash = compute_file_hash(file_path)
                existing = self.db.get_file_record(file_path)

                if (
                    not force_reindex
                    and existing
                    and existing["file_hash"] == file_hash
                    and existing["status"] == "indexed"
                ):
                    files_skipped_unchanged += 1
                    continue

                chunks = parse_file(file_path, language)

                # Generate embeddings for all chunks in this file
                embeddings = [None] * len(chunks)
                if chunks:
                    embed_texts = [_build_embedding_text(c) for c in chunks]
                    try:
                        embeddings = self.embedder.embed_texts(embed_texts)
                    except Exception as emb_err:
                        warnings.append(
                            f"Embeddings failed for {os.path.basename(file_path)} "
                            f"(stored for keyword search only): {emb_err}"
                        )

                # Update DB: upsert file record, clear stale chunks, insert fresh chunks
                self.db.upsert_file_record(
                    file_path=file_path,
                    repo_root=abs_repo,
                    file_hash=file_hash,
                    language=language,
                    status="indexed",
                    error_msg=None,
                )
                self.db.delete_file_chunks(file_path)

                for chunk, emb in zip(chunks, embeddings):
                    self.db.insert_chunk(
                        file_path=chunk.file_path,
                        language=chunk.language,
                        chunk_type=chunk.chunk_type,
                        symbol_name=chunk.symbol_name,
                        parent_symbol=chunk.parent_symbol,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        code=chunk.code,
                        docstring=chunk.docstring,
                        imports=chunk.imports,
                        calls=chunk.calls,
                        embedding=emb,
                    )
                    chunks_created += 1

                files_indexed += 1

            except Exception as e:
                err_msg = str(e)
                errors.append({"file_path": file_path, "error": err_msg})
                try:
                    self.db.upsert_file_record(
                        file_path=file_path,
                        repo_root=abs_repo,
                        file_hash="",
                        language=language,
                        status="error",
                        error_msg=err_msg,
                    )
                except Exception:
                    pass

        return {
            "status": "completed_with_errors" if errors else "success",
            "repo_path": abs_repo,
            "files_indexed": files_indexed,
            "files_skipped_unchanged": files_skipped_unchanged,
            "files_removed": removed_count,
            "unsupported_files_ignored": len(unsupported_files),
            "chunks_created": chunks_created,
            "errors": errors,
            "warnings": warnings,
        }