"""
chunking.py
-----------
Splits long paper text into smaller chunks for embedding and retrieval.

Smaller chunks improve search accuracy — the retriever can find
the exact paragraph that answers a question instead of searching
an entire 20-page document at once.

Uses LangChain's RecursiveCharacterTextSplitter with 500–800 character chunks.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(
    text: str,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[str]:
    """
    Split text into overlapping chunks optimized for retrieval.

    Args:
        text: Full paper text from pdf_loader.
        chunk_size: Target size per chunk (500–800 recommended).
        chunk_overlap: Overlap between chunks to preserve context
                       at chunk boundaries.

    Returns:
        List of text chunk strings.
    """
    if not text or not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Try to split on natural boundaries first
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_text(text)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def create_chunk_documents(
    text: str,
    paper_id: str,
    chunk_size: int = 700,
    chunk_overlap: int = 100,
) -> list[dict]:
    """
    Create chunk records with metadata for vector storage.

    Each chunk gets a unique ID and stores which paper it came from,
    which helps when searching across multiple papers.

    Args:
        text: Full paper text.
        paper_id: Unique identifier (usually the filename).
        chunk_size: Target chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of dicts with keys: id, text, metadata.
    """
    chunks = create_chunks(text, chunk_size, chunk_overlap)
    documents: list[dict] = []

    for index, chunk in enumerate(chunks):
        documents.append(
            {
                "id": f"{paper_id}_chunk_{index}",
                "text": chunk,
                "metadata": {
                    "paper_id": paper_id,
                    "chunk_index": index,
                    "source": paper_id,
                },
            }
        )

    return documents
