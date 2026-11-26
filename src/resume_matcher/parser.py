"""
parser.py
---------
Stage M1: Document Parsing.

Class : DocumentParser
Public API : extract_text(file) -> str

Supported formats: PDF (.pdf), DOCX (.docx), plain text (.txt / pasted text).

Important:  extract_text returns the raw extracted string which may still
contain contact information.  The pipeline must call
TextPreprocessor.remove_contact_info() immediately after this call so that
personal data is never stored in the ResumeDocument.raw_text field.

Two-column heuristic limitation:
    The column-detection algorithm identifies two columns by inspecting where
    text blocks begin on the page.  It works well for standard left/right resume
    layouts but may produce an unexpected reading order on mixed or more than
    two column layouts.  In those cases text is still extracted; only the order
    may differ from the visual order.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import BinaryIO, Union

import config
from resume_matcher.errors import ParsingError

logger = logging.getLogger(__name__)

# Type alias for files accepted by extract_text
FileInput = Union[str, Path, BinaryIO]


class DocumentParser:
    """Stage M1: Extract raw text from a resume file.

    Supported formats: PDF, DOCX, TXT (file path or file-like object).
    """

    def extract_text(self, file: FileInput) -> str:
        """Extract and return raw text from *file*.

        Args:
            file: A ``str`` / ``pathlib.Path`` pointing to the file on disk,
                  or a binary file-like object with a ``.name`` attribute
                  (e.g. ``streamlit.runtime.uploaded_file_manager.UploadedFile``).

        Returns:
            The full extracted plain-text string.  Contact info is NOT yet
            removed; call ``TextPreprocessor.remove_contact_info`` next.

        Raises:
            ParsingError: If the file cannot be read or produces no usable text.
        """
        name, ext = self._name_and_ext(file)
        logger.info("Parsing file '%s' (extension: %s)", name, ext)
        try:
            if ext == ".pdf":
                return self._extract_pdf(file)
            if ext == ".docx":
                return self._extract_docx(file)
            # .txt, empty extension, or anything else → try plain text
            return self._extract_plain(file)
        except ParsingError:
            raise
        except Exception as exc:
            raise ParsingError(
                f"Could not read the file '{name}'. "
                "Please check the file is not corrupted and try again."
            ) from exc

    # ------------------------------------------------------------------
    # PDF
    # ------------------------------------------------------------------

    def _extract_pdf(self, file: FileInput) -> str:
        """Extract text from a PDF using PyMuPDF, falling back to pdfplumber.

        PyMuPDF's native _mupdf.pyd DLL can be blocked by Windows Application
        Control policies; when that happens we transparently fall back to the
        pure-Python pdfplumber extractor while preserving the two-column
        reading-order heuristic.
        """
        try:
            import fitz  # PyMuPDF — imported here so the module loads without it
        except (ImportError, OSError, ModuleNotFoundError) as exc:
            logger.warning("PyMuPDF unavailable (%s); falling back to pdfplumber.", exc)
            return self._extract_pdf_pdfplumber(file)

        if hasattr(file, "read"):
            raw_bytes = file.read()
            try:
                doc = fitz.open(stream=raw_bytes, filetype="pdf")
            except Exception as exc:
                raise ParsingError(
                    "The file does not appear to be a valid PDF. "
                    "Try a different file or paste your resume text."
                ) from exc
        else:
            try:
                doc = fitz.open(str(file))
            except Exception as exc:
                raise ParsingError(
                    "The file does not appear to be a valid PDF. "
                    "Try a different file or paste your resume text."
                ) from exc

        pages_text = []
        for page in doc:
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            pages_text.append(self._read_blocks(blocks, page.rect.width))
        doc.close()

        full_text = "\n".join(pages_text).strip()
        if len(full_text) < config.MIN_PDF_CHARS:
            raise ParsingError(
                "No readable text was found. The file may be a scanned image, "
                "which is not supported. "
                "Try a text-based PDF or paste your resume text."
            )
        return full_text

    def _extract_pdf_pdfplumber(self, file: FileInput) -> str:
        """Pure-Python PDF text extraction via pdfplumber (no native DLLs)."""
        import io
        import pdfplumber

        try:
            if hasattr(file, "read"):
                raw_bytes = file.read()
                pdf = pdfplumber.open(io.BytesIO(raw_bytes))
            else:
                pdf = pdfplumber.open(str(file))
        except Exception as exc:
            raise ParsingError(
                "The file does not appear to be a valid PDF. "
                "Try a different file or paste your resume text."
            ) from exc

        pages_text: list[str] = []
        try:
            for page in pdf.pages:
                words = page.extract_words() or []
                blocks = self._words_to_blocks(words)
                pages_text.append(self._read_blocks(blocks, float(page.width)))
        finally:
            pdf.close()

        full_text = "\n".join(pages_text).strip()
        if len(full_text) < config.MIN_PDF_CHARS:
            raise ParsingError(
                "No readable text was found. The file may be a scanned image, "
                "which is not supported. "
                "Try a text-based PDF or paste your resume text."
            )
        return full_text

    @staticmethod
    def _words_to_blocks(words: list[dict]) -> list[tuple]:
        """Group pdfplumber word dicts into (x0, top, x1, bottom, text) blocks.

        Words on the same visual line (similar ``top``) that are horizontally
        close (gap <= 25 pt) are merged into one line block; wide horizontal gaps
        (e.g. between two columns) start a separate block so column detection
        can separate left and right columns accurately.
        """
        if not words:
            return []

        sorted_words = sorted(words, key=lambda w: (round(w["top"], 1), w["x0"]))
        blocks: list[list] = []  # [x0, top, x1, bottom, [tokens]]
        for w in sorted_words:
            wx0, wtop, wx1, wbot, wtext = (
                float(w["x0"]),
                float(w["top"]),
                float(w["x1"]),
                float(w["bottom"]),
                str(w["text"]),
            )
            if (
                blocks
                and abs(wtop - blocks[-1][1]) <= 4.0
                and (wx0 - blocks[-1][2]) <= 25.0
                and wx0 >= blocks[-1][0]
            ):
                blk = blocks[-1]
                blk[2] = max(blk[2], wx1)
                blk[3] = max(blk[3], wbot)
                blk[4].append(wtext)
            else:
                blocks.append([wx0, wtop, wx1, wbot, [wtext]])

        return [
            (b[0], b[1], b[2], b[3], " ".join(b[4]))
            for b in blocks
        ]

    def _read_blocks(self, blocks: list, page_width: float) -> str:
        """Join text blocks for one page in the correct reading order."""
        if not blocks:
            return ""
        ordered = self._sort_blocks(blocks, page_width)
        return "\n".join(b[4].strip() for b in ordered if b[4].strip())

    def _sort_blocks(self, blocks: list, page_width: float) -> list:
        """Return blocks sorted in reading order.

        For two-column layouts: left column top-to-bottom, then right column.
        For single-column layouts: top-to-bottom, left-to-right.
        """
        if self._is_two_column(blocks, page_width):
            mid = page_width / 2
            left = sorted([b for b in blocks if b[0] < mid], key=lambda b: b[1])
            right = sorted([b for b in blocks if b[0] >= mid], key=lambda b: b[1])
            return left + right
        return sorted(blocks, key=lambda b: (b[1], b[0]))

    @staticmethod
    def _is_two_column(blocks: list, page_width: float) -> bool:
        """Heuristic: true when blocks clearly form two columns.

        Requires ≥2 blocks starting in the left third of the page AND
        ≥2 blocks starting in the right half, each group ≥25% of all blocks.
        """
        if len(blocks) < 4:
            return False
        left = sum(1 for b in blocks if b[0] < page_width / 3)
        right = sum(1 for b in blocks if b[0] >= page_width / 2)
        total = len(blocks)
        return (
            left >= 2
            and right >= 2
            and left / total >= 0.25
            and right / total >= 0.25
        )

    # ------------------------------------------------------------------
    # DOCX
    # ------------------------------------------------------------------

    def _extract_docx(self, file: FileInput) -> str:
        """Extract text from a DOCX in document order (paragraphs + table cells)."""
        from docx import Document as DocxDocument
        from docx.oxml.ns import qn

        doc = DocxDocument(file)
        parts: list[str] = []
        for element in doc.element.body:
            tag = element.tag.split("}")[-1] if "}" in element.tag else element.tag
            if tag == "p":
                text = "".join(
                    node.text or ""
                    for node in element.iter(qn("w:t"))
                )
                if text.strip():
                    parts.append(text.strip())
            elif tag == "tbl":
                self._collect_table_text(element, parts)
        return "\n".join(parts)

    @staticmethod
    def _collect_table_text(tbl_element, parts: list[str]) -> None:
        """Append cell texts from a table element in row order."""
        from docx.oxml.ns import qn

        for row in tbl_element.iter(qn("w:tr")):
            for cell in row.iter(qn("w:tc")):
                cell_text = "".join(
                    node.text or "" for node in cell.iter(qn("w:t"))
                )
                if cell_text.strip():
                    parts.append(cell_text.strip())

    # ------------------------------------------------------------------
    # Plain text
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_plain(file: FileInput) -> str:
        """Read a plain-text file with UTF-8 fallback to latin-1."""
        if isinstance(file, (str, Path)):
            path = Path(file)
            try:
                return path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                return path.read_text(encoding="latin-1")
        raw = file.read()
        if isinstance(raw, str):
            return raw
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("latin-1")

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _name_and_ext(file: FileInput) -> tuple[str, str]:
        """Return ``(filename, lowercase_extension)`` from a path or file object."""
        if isinstance(file, (str, Path)):
            p = Path(file)
            return p.name, p.suffix.lower()
        name = getattr(file, "name", "uploaded_file")
        return name, Path(str(name)).suffix.lower()
