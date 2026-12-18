"""Document ingestion and sentence-aware overlapping chunking."""

from dataclasses import dataclass, field
from io import BytesIO
import re
import uuid
from pypdf import PdfReader


@dataclass
class TextChunk:
    """A single indexed chunk with source provenance."""

    chunk_id: str
    doc_id: str
    source: str
    text: str
    chunk_index: int
    metadata: dict[str, str | int] = field(default_factory=dict)


def extract_text_from_bytes(filename: str, content: bytes) -> str:
    """Extract plain text from PDF, Markdown, or TXT bytes."""
    lower = filename.lower()
    if lower.endswith(".pdf"):
        reader = PdfReader(BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    return content.decode("utf-8", errors="replace")


def chunk_text(
    text: str,
    doc_id: str,
    source: str,
    chunk_size: int = 450,
    chunk_overlap: int = 80,
) -> list[TextChunk]:
    """Split text into overlapping chunks preferring paragraph/sentence boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    if not cleaned:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            units.append(para)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            units.extend(s.strip() for s in sentences if s.strip())

    chunks: list[TextChunk] = []
    current = ""
    idx = 0

    for unit in units:
        candidate = f"{current}\n{unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(
                    TextChunk(
                        chunk_id=f"{doc_id}_c{idx}",
                        doc_id=doc_id,
                        source=source,
                        text=current,
                        chunk_index=idx,
                        metadata={"char_length": len(current)},
                    )
                )
                idx += 1
                overlap_text = current[-chunk_overlap:] if chunk_overlap > 0 else ""
                current = f"{overlap_text} {unit}".strip() if overlap_text else unit
            else:
                # Single unit exceeds chunk_size: hard split cleanly
                for start in range(0, len(unit), max(1, chunk_size - chunk_overlap)):
                    part = unit[start : start + chunk_size].strip()
                    if part:
                        chunks.append(
                            TextChunk(
                                chunk_id=f"{doc_id}_c{idx}",
                                doc_id=doc_id,
                                source=source,
                                text=part,
                                chunk_index=idx,
                                metadata={"char_length": len(part)},
                            )
                        )
                        idx += 1
                current = ""

    if current:
        chunks.append(
            TextChunk(
                chunk_id=f"{doc_id}_c{idx}",
                doc_id=doc_id,
                source=source,
                text=current,
                chunk_index=idx,
                metadata={"char_length": len(current)},
            )
        )
    return chunks


def generate_doc_id(filename: str) -> str:
    """Create a short deterministic-looking unique document ID."""
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", filename.rsplit(".", 1)[0]).strip("_").lower()
    return f"{stem[:24]}_{uuid.uuid4().hex[:6]}"
