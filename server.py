import os
import sys
from typing import Any, Dict, Optional

# Ensure sibling modules resolve regardless of working directory (VS Code / MCP clients)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Silence non-JSON warnings so stdio MCP transport stays clean
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

from mcp.server.mcpserver import MCPServer

from database import CodeContextDB
from indexer import RepositoryIndexer
from search import Embedder, HybridSearcher

# Initialize MCP server and core services
mcp = MCPServer(
    "code-context-mcp",
    instructions=(
        "Code Context MCP Server: index local repositories, run hybrid semantic + keyword code "
        "search, inspect full code chunks and call relationships, and store/retrieve reusable "
        "knowledge notes about the codebase."
    ),
)

db = CodeContextDB()
embedder = Embedder()
indexer = RepositoryIndexer(db, embedder)
searcher = HybridSearcher(db, embedder)


@mcp.tool()
def index_repository(repo_path: str, force_reindex: bool = False) -> Dict[str, Any]:
    """
    Scan and index a local source-code repository (Python, Java, JavaScript/JSX).
    Skips unchanged files automatically using SHA-256 hashes and removes deleted files
    from the index unless force_reindex=True.
    """
    try:
        return indexer.index_repository(repo_path=repo_path, force_reindex=force_reindex)
    except Exception as e:
        return {"status": "error", "error": f"Indexing failed: {e}"}


@mcp.tool()
def search_code(
    query: str,
    mode: str = "hybrid",
    top_k: int = 5,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Search the indexed codebase using natural language or code identifiers.
    - mode: 'hybrid' (default, RRF combining semantic + keyword), 'semantic', or 'keyword'
    - top_k: number of top-ranked chunks to return (1-20)
    - language: optional filter ('python', 'java', or 'javascript')
    Also surfaces any matching reusable knowledge notes for extra context.
    """
    try:
        clamped_k = max(1, min(int(top_k), 20))
        result = searcher.search(query=query, mode=mode, top_k=clamped_k, language=language)
        # Attach relevant stored knowledge notes automatically when available
        related_notes = db.search_notes(query)[:3]
        if related_notes:
            result["related_knowledge_notes"] = related_notes
        return result
    except Exception as e:
        return {"status": "error", "error": f"Search failed: {e}", "results": []}


@mcp.tool()
def get_code_chunk(chunk_id: int, include_full_file: bool = False) -> Dict[str, Any]:
    """
    Retrieve the complete source code and metadata for a specific chunk_id returned by search_code.
    Set include_full_file=True to also return the full contents of the containing source file.
    """
    try:
        chunk = db.get_chunk_by_id(chunk_id)
        if not chunk:
            return {"status": "error", "error": f"Chunk ID {chunk_id} not found."}

        response: Dict[str, Any] = {"status": "success", "chunk": chunk}
        if include_full_file:
            file_path = chunk["file_path"]
            if os.path.exists(file_path):
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    response["full_file_source"] = f.read()
            else:
                response["full_file_warning"] = (
                    f"Source file no longer exists on disk: {file_path}. Re-run index_repository to sync."
                )
        return response
    except Exception as e:
        return {"status": "error", "error": f"Failed to retrieve chunk {chunk_id}: {e}"}


@mcp.tool()
def get_related_code(chunk_id: int) -> Dict[str, Any]:
    """
    Explore relationships and dependencies for a code chunk:
    file imports, outgoing function/method calls and their definitions in the repo,
    incoming callers referencing this symbol, and sibling symbols in the same file.
    """
    try:
        related = db.get_related_chunks(chunk_id)
        if "error" in related:
            return {"status": "error", **related}
        return {"status": "success", **related}
    except Exception as e:
        return {"status": "error", "error": f"Failed to inspect relationships: {e}"}


@mcp.tool()
def save_codebase_note(
    topic: str,
    note: str,
    related_file: Optional[str] = None,
    tags: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Save or update a reusable knowledge note about the codebase (architecture decisions,
    conventions, tricky bugs, setup details) so AI assistants retain context across sessions.
    If a note with the same topic already exists, it is updated in place.
    """
    try:
        if not topic.strip() or not note.strip():
            return {"status": "error", "error": "Both 'topic' and 'note' must be non-empty."}
        note_id = db.save_note(topic=topic, note=note, related_file=related_file, tags=tags)
        return {
            "status": "success",
            "note_id": note_id,
            "topic": topic.strip(),
            "message": "Knowledge note saved and available for future sessions.",
        }
    except Exception as e:
        return {"status": "error", "error": f"Failed to save note: {e}"}


@mcp.tool()
def get_codebase_notes(query: Optional[str] = None) -> Dict[str, Any]:
    """
    Retrieve previously stored knowledge notes about the codebase.
    Pass an optional query to filter by topic, content, tags, or file path; omit to list recent notes.
    """
    try:
        notes = db.search_notes(query)
        return {"status": "success", "count": len(notes), "notes": notes}
    except Exception as e:
        return {"status": "error", "error": f"Failed to retrieve notes: {e}"}


@mcp.tool()
def get_index_status() -> Dict[str, Any]:
    """
    Show repository indexing status: total indexed files, code chunks by language,
    stored knowledge notes count, last indexed timestamp, and any file-level errors.
    """
    try:
        return {"status": "success", **db.get_status()}
    except Exception as e:
        return {"status": "error", "error": f"Failed to read index status: {e}"}


@mcp.resource("codebase://status")
def status_resource() -> str:
    """Expose current repository index status as a readable MCP resource."""
    import json

    return json.dumps(db.get_status(), indent=2)


if __name__ == "__main__":
    mcp.run(transport="stdio")