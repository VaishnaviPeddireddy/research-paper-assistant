"""
qa_engine.py
------------
Question-answering engine using retrieval-only approach.

No LLM required — retrieves the most relevant chunks from ChromaDB
and composes an answer from the retrieved text.

This implements the core RAG (Retrieval-Augmented Generation) retrieval
step without a generative model, keeping the project lightweight.
"""

import re

from src.vector_store import VectorStore


# Map common question types to better search queries
QUESTION_QUERY_MAP: dict[str, str] = {
    "dataset": "dataset benchmark corpus training data evaluation data",
    "model": "model architecture neural network algorithm approach",
    "accuracy": "accuracy performance results evaluation metrics score",
    "limitation": "limitations challenges constraints future work weaknesses",
    "method": "methodology methods approach experimental setup procedure",
    "result": "results findings performance outcomes evaluation",
    "conclusion": "conclusion discussion summary contributions",
}


def _enhance_query(question: str) -> str:
    """
    Expand the user question with related terms for better retrieval.

    Detects question intent (dataset, model, etc.) and appends
  relevant keywords to improve semantic search accuracy.
    """
    question_lower = question.lower()
    extra_terms: list[str] = []

    for keyword, expansion in QUESTION_QUERY_MAP.items():
        if keyword in question_lower:
            extra_terms.append(expansion)

    if extra_terms:
        return f"{question} {' '.join(extra_terms)}"
    return question


def _extract_relevant_sentences(text: str, question: str, max_sentences: int = 3) -> list[str]:
    """
    From a retrieved chunk, pick sentences most relevant to the question.

    Scores sentences by word overlap with the question.
    """
    question_words = set(re.findall(r"\b\w{3,}\b", question.lower()))
    sentences = re.split(r"(?<=[.!?])\s+", text)

    scored: list[tuple[float, str]] = []
    for sentence in sentences:
        if len(sentence.strip()) < 15:
            continue
        sentence_words = set(re.findall(r"\b\w{3,}\b", sentence.lower()))
        overlap = len(question_words & sentence_words)
        if overlap > 0:
            scored.append((overlap / max(len(question_words), 1), sentence.strip()))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [s for _, s in scored[:max_sentences]]


def answer_question(
    question: str,
    store: VectorStore,
    paper_id: str | None = None,
    n_results: int = 4,
) -> dict:
    """
    Answer a user question using retrieved paper chunks.

    Args:
        question: Natural language question from the user.
        store: VectorStore with indexed paper chunks.
        paper_id: Optional — limit search to one paper.
        n_results: Number of chunks to retrieve.

    Returns:
        Dict with keys:
            - answer: Composed answer text
            - sources: List of source chunks with scores
            - confidence: High/Medium/Low based on retrieval scores
    """
    if not question.strip():
        return {
            "answer": "Please enter a question.",
            "sources": [],
            "confidence": "Low",
        }

    enhanced_query = _enhance_query(question)
    results = store.search(enhanced_query, n_results=n_results, paper_id=paper_id)

    if not results:
        return {
            "answer": "No relevant information found. Try uploading a paper first "
            "or rephrasing your question.",
            "sources": [],
            "confidence": "Low",
        }

    # Extract the most relevant sentences from each retrieved chunk
    answer_parts: list[str] = []
    for result in results:
        sentences = _extract_relevant_sentences(result["text"], question)
        if sentences:
            answer_parts.extend(sentences)
        elif result["score"] > 0.3:
            # Use the chunk directly if no sentence-level match
            answer_parts.append(result["text"][:300])

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique_parts: list[str] = []
    for part in answer_parts:
        if part not in seen:
            seen.add(part)
            unique_parts.append(part)

    if not unique_parts:
        unique_parts = [results[0]["text"][:400]]

    answer = " ".join(unique_parts[:4])

    # Determine confidence from top retrieval score
    top_score = results[0]["score"]
    if top_score > 0.6:
        confidence = "High"
    elif top_score > 0.4:
        confidence = "Medium"
    else:
        confidence = "Low"

    return {
        "answer": answer,
        "sources": results,
        "confidence": confidence,
    }


def keyword_search(
    keyword: str,
    store: VectorStore,
    paper_id: str | None = None,
    n_results: int = 8,
) -> list[dict]:
    """
    Search papers for a specific keyword or topic.

    Uses semantic search so related terms are also found
    (e.g., searching "Transformer" may also find "attention mechanism").

    Args:
        keyword: Search term (e.g., "RAG", "fine-tuning").
        store: VectorStore instance.
        paper_id: Optional paper filter.
        n_results: Number of results to return.

    Returns:
        List of matching chunks with text, metadata, and score.
    """
    if not keyword.strip():
        return []

    return store.search(keyword, n_results=n_results, paper_id=paper_id)


def detect_research_gaps(
    text: str,
    store: VectorStore,
    paper_id: str | None = None,
) -> dict[str, str]:
    """
    Identify potential research gaps and future work opportunities.

    Searches for limitation and future work sections, then
    suggests areas for further research.
    """
    gap_queries = [
        "limitations challenges constraints weaknesses",
        "future work future research open problems",
        "unsolved problems remaining challenges",
    ]

    all_results: list[dict] = []
    for query in gap_queries:
        results = store.search(query, n_results=3, paper_id=paper_id)
        all_results.extend(results)

    # Deduplicate by text content
    seen_texts: set[str] = set()
    unique_results: list[dict] = []
    for r in all_results:
        text_key = r["text"][:100]
        if text_key not in seen_texts:
            seen_texts.add(text_key)
            unique_results.append(r)

    # Also search directly in full text for limitation patterns
    limitation_pattern = re.compile(
        r"[^.]*\b(future work|open problem|remain(?:s)? unsolved|"
        r"further research|limitation|challenge)[^.]*\.",
        re.IGNORECASE,
    )
    direct_matches = limitation_pattern.findall(text)

    limitations = "\n".join(
        f"• {r['text'][:250]}" for r in unique_results[:4]
    )

    future_work = ""
    future_results = store.search(
        "future work research directions opportunities",
        n_results=3,
        paper_id=paper_id,
    )
    if future_results:
        future_work = "\n".join(
            f"• {r['text'][:250]}" for r in future_results
        )

    suggestions = _generate_gap_suggestions(unique_results, direct_matches)

    return {
        "limitations": limitations or "No explicit limitations found.",
        "future_work": future_work or "No future work section clearly identified.",
        "research_opportunities": suggestions,
    }


def _generate_gap_suggestions(
    search_results: list[dict],
    direct_matches: list[str],
) -> str:
    """
    Suggest research opportunities based on identified gaps.

    Rule-based: looks for phrases indicating open problems.
    """
    gap_indicators = [
        "future work", "open problem", "remains challenging",
        "not addressed", "limited to", "further research",
        "unsolved", "lack of", "does not consider",
    ]

    suggestions: list[str] = []
    all_text = " ".join(r["text"].lower() for r in search_results)

    for indicator in gap_indicators:
        if indicator in all_text:
            suggestions.append(
                f"Explore areas related to: '{indicator}' — "
                f"mentioned as an open challenge in this paper."
            )

    if not suggestions and direct_matches:
        suggestions.append(
            "Review the limitations section for specific gaps "
            "that could become research project ideas."
        )

    if not suggestions:
        suggestions = [
            "Compare this paper's methodology with newer approaches.",
            "Investigate whether the reported limitations have been addressed in recent work.",
            "Extend the dataset or evaluation metrics used in this study.",
        ]

    return "\n".join(f"• {s}" for s in suggestions[:5])
