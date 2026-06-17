"""
pdf_loader.py
-------------
Reads PDF research papers and extracts clean plain text.

Uses PyPDF to read each page and returns a single string
suitable for chunking and embedding.
"""

import re
from pathlib import Path

from pypdf import PdfReader


def clean_text(text: str) -> str:
    """
    Remove extra whitespace and common PDF artifacts.

    PDF extraction often produces broken words, multiple spaces,
    and stray line breaks — this function normalizes the text.
    """
    # Replace multiple spaces/newlines with a single space
    text = re.sub(r"\s+", " ", text)
    # Remove non-printable characters (keeps letters, numbers, punctuation)
    text = re.sub(r"[^\x20-\x7E\n]", "", text)
    return text.strip()


def load_pdf(file_path: str | Path) -> str:
    """
    Load a PDF file and return its full text content.

    Args:
        file_path: Path to the PDF file on disk.

    Returns:
        Cleaned plain text extracted from all pages.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If no text could be extracted.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    reader = PdfReader(str(path))
    pages_text: list[str] = []

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            pages_text.append(page_text)

    if not pages_text:
        raise ValueError(f"No text could be extracted from: {path.name}")

    full_text = "\n".join(pages_text)
    return clean_text(full_text)


def save_uploaded_pdf(uploaded_file, save_dir: str | Path) -> Path:
    """
    Save a Streamlit uploaded file to the papers/ directory.

    Args:
        uploaded_file: Streamlit UploadedFile object.
        save_dir: Directory where PDFs are stored.

    Returns:
        Path to the saved PDF file.
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    destination = save_path / uploaded_file.name
    with open(destination, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return destination
