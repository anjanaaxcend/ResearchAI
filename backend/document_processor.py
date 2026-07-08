"""
document_processor.py
Handles parsing of PDF, DOCX, and TXT files into overlapping text chunks.
"""
import io
import re
from typing import List, Dict


class DocumentProcessor:
    def __init__(self, chunk_size: int = 600, overlap: int = 100):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def process(self, filename: str, content: bytes) -> List[Dict]:
        """Parse file bytes into a list of text chunks with metadata."""
        ext = filename.lower().rsplit(".", 1)[-1]

        if ext == "pdf":
            text = self._extract_pdf(content)
        elif ext in ("docx", "doc"):
            text = self._extract_docx(content)
        else:
            text = content.decode("utf-8", errors="replace")

        text = self._clean_text(text)
        return self._chunk_text(text, filename)

    # ------------------------------------------------------------------
    def _extract_pdf(self, content: bytes) -> str:
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(stream=content, filetype="pdf")
            pages = [page.get_text() for page in doc]
            return "\n\n".join(pages)
        except Exception as exc:
            return f"[PDF extraction error: {exc}]"

    def _extract_docx(self, content: bytes) -> str:
        try:
            from docx import Document
            doc = Document(io.BytesIO(content))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as exc:
            return f"[DOCX extraction error: {exc}]"

    def _clean_text(self, text: str) -> str:
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        return text.strip()

    def _chunk_text(self, text: str, filename: str) -> List[Dict]:
        """Split text into overlapping chunks by sentence boundaries."""
        # Split on sentence-ending punctuation
        sentences = re.split(r"(?<=[.!?])\s+", text)

        chunks: List[Dict] = []
        current = ""
        chunk_index = 0

        for sentence in sentences:
            if len(current) + len(sentence) > self.chunk_size and current:
                chunks.append(
                    {
                        "text": current.strip(),
                        "document": filename,
                        "chunk_index": chunk_index,
                    }
                )
                # Carry over the last ~overlap chars for context continuity
                words = current.split()
                keep = max(1, self.overlap // 6)
                current = " ".join(words[-keep:]) + " " + sentence
                chunk_index += 1
            else:
                current = (current + " " + sentence).strip() if current else sentence

        if current.strip():
            chunks.append(
                {
                    "text": current.strip(),
                    "document": filename,
                    "chunk_index": chunk_index,
                }
            )

        return chunks
