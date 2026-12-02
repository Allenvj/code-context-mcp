import hashlib
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import tree_sitter_java as tsjava
import tree_sitter_javascript as tsjavascript
import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

# Directories to ignore while scanning a repository
IGNORED_DIRS: Set[str] = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    "target",
    ".idea",
    ".vscode",
    ".next",
    "coverage",
}

# Supported file extensions mapped to language keys
EXTENSION_TO_LANGUAGE: Dict[str, str] = {
    ".py": "python",
    ".java": "java",
    ".js": "javascript",
    ".jsx": "javascript",
}


@dataclass
class CodeChunk:
    file_path: str
    language: str
    chunk_type: str
    symbol_name: str
    parent_symbol: Optional[str]
    start_line: int
    end_line: int
    code: str
    docstring: str = ""
    imports: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)


def _make_parser(lang_capsule) -> Parser:
    """Create a Tree-sitter parser compatible across tree-sitter 0.21–0.25+."""
    lang = Language(lang_capsule)
    try:
        return Parser(lang)
    except TypeError:
        parser = Parser()
        parser.set_language(lang)
        return parser


PARSERS: Dict[str, Parser] = {
    "python": _make_parser(tspython.language()),
    "java": _make_parser(tsjava.language()),
    "javascript": _make_parser(tsjavascript.language()),
}


def compute_file_hash(file_path: str) -> str:
    """Compute SHA-256 hash of a file to detect edits without re-indexing unchanged files."""
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha.update(block)
    return sha.hexdigest()


def scan_repository(repo_path: str) -> Tuple[List[Tuple[str, str]], List[str]]:
    """
    Scan a local repository for supported source files.
    Returns: (supported_files [(abs_path, language)], skipped_files [abs_path])
    """
    supported: List[Tuple[str, str]] = []
    skipped: List[str] = []

    for root, dirs, files in os.walk(repo_path):
        # Prune ignored directories in-place
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".")]
        for fname in files:
            full_path = os.path.abspath(os.path.join(root, fname))
            _, ext = os.path.splitext(fname)
            lang = EXTENSION_TO_LANGUAGE.get(ext.lower())
            if lang:
                supported.append((full_path, lang))
            else:
                skipped.append(full_path)

    return supported, skipped


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_imports(root: Node, source_bytes: bytes, language: str) -> List[str]:
    import_types = {
        "python": {"import_statement", "import_from_statement"},
        "java": {"import_declaration"},
        "javascript": {"import_statement"},
    }[language]

    imports: List[str] = []
    stack = [root]
    while stack:
        curr = stack.pop()
        if curr.type in import_types:
            imports.append(_node_text(curr, source_bytes).strip())
        else:
            stack.extend(reversed(curr.children))
    return imports


def _extract_calls(node: Node, source_bytes: bytes, language: str) -> List[str]:
    """Extract function/method names called inside a given AST node."""
    calls: Set[str] = set()
    stack = [node]

    while stack:
        curr = stack.pop()
        if language == "python" and curr.type == "call":
            func = curr.child_by_field_name("function")
            if func:
                if func.type == "identifier":
                    calls.add(_node_text(func, source_bytes))
                elif func.type == "attribute":
                    attr = func.child_by_field_name("attribute")
                    if attr:
                        calls.add(_node_text(attr, source_bytes))

        elif language == "java":
            if curr.type == "method_invocation":
                name = curr.child_by_field_name("name")
                if name:
                    calls.add(_node_text(name, source_bytes))
            elif curr.type == "object_creation_expression":
                typ = curr.child_by_field_name("type")
                if typ:
                    calls.add(_node_text(typ, source_bytes))

        elif language == "javascript" and curr.type == "call_expression":
            func = curr.child_by_field_name("function")
            if func:
                if func.type == "identifier":
                    calls.add(_node_text(func, source_bytes))
                elif func.type == "member_expression":
                    prop = func.child_by_field_name("property")
                    if prop:
                        calls.add(_node_text(prop, source_bytes))

        stack.extend(reversed(curr.children))

    return sorted(calls)


def _extract_docstring(node: Node, source_bytes: bytes, language: str) -> str:
    """Extract Python docstrings or immediately preceding comments in Java/JS."""
    if language == "python":
        body = node.child_by_field_name("body")
        if body and body.children:
            first_stmt = body.children[0]
            if first_stmt.type == "expression_statement" and first_stmt.children:
                expr = first_stmt.children[0]
                if expr.type == "string":
                    return _node_text(expr, source_bytes).strip("\"' \n\t")
    else:
        prev = node.prev_sibling
        if prev and prev.type in {"comment", "block_comment", "line_comment"}:
            return _node_text(prev, source_bytes).strip()
    return ""


def _get_symbol_name(node: Node, source_bytes: bytes) -> str:
    name_node = node.child_by_field_name("name")
    if name_node:
        return _node_text(name_node, source_bytes)
    for child in node.children:
        if child.type in {"identifier", "property_identifier"}:
            return _node_text(child, source_bytes)
    return "<anonymous>"


def parse_file(file_path: str, language: str) -> List[CodeChunk]:
    """Parse a source file into structural CodeChunks using Tree-sitter."""
    if language not in PARSERS:
        raise ValueError(f"Unsupported language: {language}")

    with open(file_path, "rb") as f:
        source_bytes = f.read()

    if not source_bytes.strip():
        return []

    tree = PARSERS[language].parse(source_bytes)
    root = tree.root_node
    file_imports = _extract_imports(root, source_bytes, language)
    chunks: List[CodeChunk] = []

    target_types = {
        "python": {
            "class_definition": "class",
            "function_definition": "function",
        },
        "java": {
            "class_declaration": "class",
            "interface_declaration": "interface",
            "enum_declaration": "enum",
            "method_declaration": "method",
            "constructor_declaration": "constructor",
        },
        "javascript": {
            "class_declaration": "class",
            "function_declaration": "function",
            "method_definition": "method",
        },
    }[language]

    def walk(node: Node, parent_class: Optional[str] = None) -> None:
        # Handle JS arrow functions assigned to variables (e.g., const fetchData = () => {})
        if language == "javascript" and node.type == "variable_declarator":
            val = node.child_by_field_name("value")
            if val and val.type in {"arrow_function", "function_expression"}:
                sym = _get_symbol_name(node, source_bytes)
                chunks.append(
                    CodeChunk(
                        file_path=file_path,
                        language=language,
                        chunk_type="function",
                        symbol_name=sym,
                        parent_symbol=parent_class,
                        start_line=node.start_point[0] + 1,
                        end_line=node.end_point[0] + 1,
                        code=_node_text(node, source_bytes),
                        docstring=_extract_docstring(node.parent or node, source_bytes, language),
                        imports=file_imports,
                        calls=_extract_calls(val, source_bytes, language),
                    )
                )
                return

        if node.type in target_types:
            chunk_type = target_types[node.type]
            symbol_name = _get_symbol_name(node, source_bytes)
            if chunk_type == "function" and parent_class:
                chunk_type = "method"

            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    language=language,
                    chunk_type=chunk_type,
                    symbol_name=symbol_name,
                    parent_symbol=parent_class,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    code=_node_text(node, source_bytes),
                    docstring=_extract_docstring(node, source_bytes, language),
                    imports=file_imports,
                    calls=_extract_calls(node, source_bytes, language),
                )
            )

            # Recurse into classes/interfaces so individual methods are also indexed separately
            next_parent = symbol_name if chunk_type in {"class", "interface", "enum"} else parent_class
            for child in node.children:
                walk(child, next_parent)
            return

        for child in node.children:
            walk(child, parent_class)

    walk(root)

    # Fallback for scripts with only top-level code (no classes/functions)
    if not chunks:
        text = source_bytes.decode("utf-8", errors="replace")
        line_count = len(text.splitlines()) or 1
        chunks.append(
            CodeChunk(
                file_path=file_path,
                language=language,
                chunk_type="module",
                symbol_name=os.path.basename(file_path),
                parent_symbol=None,
                start_line=1,
                end_line=line_count,
                code=text,
                docstring="",
                imports=file_imports,
                calls=_extract_calls(root, source_bytes, language),
            )
        )

    return chunks