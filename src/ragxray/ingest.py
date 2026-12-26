"""Corpus ingestion for .md, .txt, .json, and .py files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Document

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".markdown", ".txt", ".json", ".py"})


def _flatten_json(value: Any, prefix: str = "") -> list[str]:
    """Convert nested JSON structures into clean searchable text lines."""
    lines: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(item, (dict, list)):
                lines.extend(_flatten_json(item, full_key))
            else:
                lines.append(f"{full_key}: {item}")
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            full_key = f"{prefix}[{idx}]"
            if isinstance(item, (dict, list)):
                lines.extend(_flatten_json(item, full_key))
            else:
                lines.append(f"{full_key}: {item}")
    else:
        label = prefix or "value"
        lines.append(f"{label}: {value}")
    return lines


def _extract_text(path: Path) -> tuple[str, str, dict[str, Any]]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower()
    metadata: dict[str, Any] = {"byte_size": len(raw.encode("utf-8"))}

    if suffix in {".md", ".markdown"}:
        first_heading = ""
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                first_heading = stripped.lstrip("#").strip()
                break
        if first_heading:
            metadata["title"] = first_heading
        return raw, "markdown", metadata

    if suffix == ".json":
        try:
            parsed = json.loads(raw)
            flattened = "\n".join(_flatten_json(parsed))
            metadata["json_flattened"] = True
            if isinstance(parsed, dict) and isinstance(parsed.get("title"), str):
                metadata["title"] = parsed["title"]
            return flattened, "json", metadata
        except json.JSONDecodeError:
            metadata["json_flattened"] = False
            return raw, "json", metadata

    if suffix == ".py":
        metadata["language"] = "python"
        return raw, "python", metadata

    return raw, "text", metadata


def load_corpus(source: str | Path, extensions: set[str] | frozenset[str] | None = None) -> list[Document]:
    """Load documents deterministically from a directory or single file.

    Supported extensions by default: ``.md``, ``.markdown``, ``.txt``, ``.json``, ``.py``.
    """
    target = Path(source)
    if not target.exists():
        raise FileNotFoundError(f"Corpus path does not exist: {target}")

    allowed = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (extensions or SUPPORTED_EXTENSIONS)}

    if target.is_file():
        files = [target] if target.suffix.lower() in allowed else []
        root = target.parent
    else:
        files = sorted(
            (p for p in target.rglob("*") if p.is_file() and p.suffix.lower() in allowed),
            key=lambda p: p.relative_to(target).as_posix(),
        )
        root = target

    if not files:
        raise ValueError(f"No supported corpus files found under {target} (extensions: {sorted(allowed)})")

    documents: list[Document] = []
    for path in files:
        rel_id = path.relative_to(root).as_posix()
        text, doc_type, metadata = _extract_text(path)
        if not text.strip():
            continue
        documents.append(
            Document(
                doc_id=rel_id,
                path=str(path.resolve()),
                text=text,
                doc_type=doc_type,
                metadata=metadata,
            )
        )

    if not documents:
        raise ValueError(f"All discovered corpus files under {target} were empty.")
    return documents
