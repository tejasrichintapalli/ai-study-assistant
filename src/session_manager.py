"""Per-session workspace isolation for documents, vector store, and OCR cache."""

from __future__ import annotations

import re
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SESSIONS_ROOT = Path("data/sessions")
_SAFE_SESSION_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


@dataclass(frozen=True)
class SessionPaths:
    """Isolated filesystem and ChromaDB collection identifiers for one session."""

    session_id: str
    root_dir: Path
    chroma_dir: Path
    ocr_cache_dir: Path
    collection_name: str


def generate_session_id() -> str:
    """Generate a unique URL/filesystem-safe session identifier."""
    return uuid.uuid4().hex


def sanitize_session_id(session_id: str) -> str:
    """Validate and return a safe session ID."""
    cleaned = session_id.strip()
    if not _SAFE_SESSION_ID_RE.match(cleaned):
        raise ValueError(
            f"Invalid session_id '{session_id}'. Expected 8-64 alphanumeric, '-' or '_' chars."
        )
    return cleaned


def get_session_paths(
    session_id: str,
    sessions_root: str | Path = DEFAULT_SESSIONS_ROOT,
) -> SessionPaths:
    """Return isolated ChromaDB and OCR cache paths for a given browser session."""
    safe_id = sanitize_session_id(session_id)
    root_dir = Path(sessions_root) / safe_id
    chroma_dir = root_dir / "chroma_db"
    ocr_cache_dir = root_dir / "ocr_cache"
    collection_name = f"study_{safe_id[:20]}"
    return SessionPaths(
        session_id=safe_id,
        root_dir=root_dir,
        chroma_dir=chroma_dir,
        ocr_cache_dir=ocr_cache_dir,
        collection_name=collection_name,
    )


def clear_session_ocr_cache(ocr_cache_dir: str | Path) -> int:
    """Delete all cached OCR JSON files belonging to this session only."""
    cache_path = Path(ocr_cache_dir)
    if not cache_path.exists():
        return 0
    removed = 0
    for item in cache_path.glob("*.json"):
        try:
            item.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def delete_session_workspace(session_paths: SessionPaths) -> None:
    """Remove a session's isolated directory tree completely."""
    if session_paths.root_dir.exists():
        shutil.rmtree(session_paths.root_dir, ignore_errors=True)
