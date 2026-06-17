"""
vector_store.py
---------------
Stores and retrieves paper chunk embeddings using ChromaDB.

ChromaDB is a local vector database — no cloud account needed.
Data is persisted to disk in the chroma_db/ folder.
"""

from pathlib import Path

import chromadb
from chromadb.config import Settings

from src.embeddings import embed_query, embed_texts


class VectorStore:
    """
    Wrapper around ChromaDB for storing and searching paper chunks.

    Each paper's chunks are stored with metadata so we can filter
    by paper when answering questions or running keyword searches.
    """

    def __init__(self, persist_directory: str | Path = "chroma_db"):
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)

        # Persistent client — data survives app restarts
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name="research_papers",
            metadata={"description": "Research paper chunks and embeddings"},
        )

    def add_documents(self, documents: list[dict]) -> int:
        """
        Add chunk documents to the vector store.

        Args:
            documents: List of dicts with keys: id, text, metadata.

        Returns:
            Number of chunks added.
        """
        if not documents:
            return 0

        ids = [doc["id"] for doc in documents]
        texts = [doc["text"] for doc in documents]
        metadatas = [doc["metadata"] for doc in documents]
        embeddings = embed_texts(texts)

        # upsert replaces existing chunks with the same ID
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(documents)

    def search(
        self,
        query: str,
        n_results: int = 5,
        paper_id: str | None = None,
    ) -> list[dict]:
        """
        Semantic search — find chunks most similar to the query.

        Args:
            query: Natural language question or keyword.
            n_results: Number of top results to return.
            paper_id: Optional filter to search within one paper only.

        Returns:
            List of result dicts with text, metadata, and similarity score.
        """
        query_embedding = embed_query(query)

        where_filter = {"paper_id": paper_id} if paper_id else None

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        parsed: list[dict] = []
        if not results["documents"] or not results["documents"][0]:
            return parsed

        for doc, meta, distance in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB returns L2 distance — lower is more similar
            similarity = 1 / (1 + distance)
            parsed.append(
                {
                    "text": doc,
                    "metadata": meta,
                    "score": round(similarity, 4),
                    "distance": round(distance, 4),
                }
            )

        return parsed

    def list_papers(self) -> list[str]:
        """Return unique paper IDs currently stored in the database."""
        all_data = self.collection.get(include=["metadatas"])
        if not all_data["metadatas"]:
            return []

        paper_ids = {meta.get("paper_id", "") for meta in all_data["metadatas"]}
        return sorted(paper_id for paper_id in paper_ids if paper_id)

    def delete_paper(self, paper_id: str) -> int:
        """
        Remove all chunks belonging to a specific paper.

        Returns:
            Number of chunks deleted.
        """
        all_data = self.collection.get(
            where={"paper_id": paper_id},
            include=["metadatas"],
        )
        if not all_data["ids"]:
            return 0

        self.collection.delete(ids=all_data["ids"])
        return len(all_data["ids"])

    def get_chunk_count(self, paper_id: str | None = None) -> int:
        """Count stored chunks, optionally filtered by paper."""
        if paper_id:
            data = self.collection.get(where={"paper_id": paper_id})
        else:
            data = self.collection.get()
        return len(data["ids"])
