"""
summarizer.py
-------------
Rule-based paper summarization — no LLM or paid API required.

Extracts key sections (abstract, methodology, results, conclusions)
using keyword patterns and sentence scoring heuristics.
"""

import re
from collections import Counter


# Section headers commonly found in academic papers
SECTION_PATTERNS: dict[str, list[str]] = {
    "abstract": [
        r"\babstract\b",
        r"\bsummary\b",
    ],
    "methodology": [
        r"\bmethodology\b",
        r"\bmethods?\b",
        r"\bapproach\b",
        r"\bexperimental\s+setup\b",
        r"\bmodel\s+architecture\b",
    ],
    "results": [
        r"\bresults?\b",
        r"\bfindings?\b",
        r"\bevaluation\b",
        r"\bperformance\b",
        r"\baccuracy\b",
    ],
    "conclusion": [
        r"\bconclusions?\b",
        r"\bdiscussion\b",
        r"\bfuture\s+work\b",
    ],
    "limitations": [
        r"\blimitations?\b",
        r"\bchallenges?\b",
        r"\bconstraints?\b",
    ],
}

# Words that often signal important sentences in research papers
IMPORTANT_KEYWORDS = {
    "propose", "proposed", "demonstrate", "demonstrates", "achieve", "achieves",
    "result", "results", "method", "methods", "dataset", "datasets", "model",
    "models", "accuracy", "performance", "improve", "improvement", "novel",
    "significant", "experiment", "experiments", "evaluate", "evaluation",
    "limitation", "limitations", "conclusion", "findings", "contribution",
}


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using simple punctuation rules."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def _find_section_text(text: str, section: str, max_chars: int = 1200) -> str:
    """
    Locate a paper section by searching for known header keywords.

    Scans the text for section headers and extracts the following
    paragraphs until the next major section is found.
    """
    patterns = SECTION_PATTERNS.get(section, [])
    text_lower = text.lower()

    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            start = match.start()
            # Grab text after the section header
            section_text = text[start : start + max_chars]
            # Stop at the next numbered section (e.g., "3. Results")
            next_section = re.search(
                r"\n\s*\d+\.?\s+[A-Z]", section_text[50:]
            )
            if next_section:
                section_text = section_text[: 50 + next_section.start()]
            return section_text.strip()

    return ""


def _score_sentence(sentence: str) -> float:
    """
    Score a sentence by keyword density and length.

    Higher scores indicate sentences likely to contain key information.
    """
    words = re.findall(r"\b\w+\b", sentence.lower())
    if not words:
        return 0.0

    keyword_hits = sum(1 for w in words if w in IMPORTANT_KEYWORDS)
    # Prefer medium-length sentences (not too short, not too long)
    length_score = min(len(words) / 30, 1.0)
    keyword_score = keyword_hits / max(len(words), 1)

    return keyword_score * 0.7 + length_score * 0.3


def _extract_top_sentences(text: str, n: int = 3) -> list[str]:
    """Return the top N highest-scoring sentences from a text block."""
    sentences = _split_sentences(text)
    if not sentences:
        return []

    scored = sorted(sentences, key=_score_sentence, reverse=True)
    # Re-sort by original order for readability
    top = scored[:n]
    top_set = set(top)
    return [s for s in sentences if s in top_set][:n]


def generate_summary(text: str) -> dict[str, str]:
    """
    Generate a structured summary of a research paper.

    Returns a dict with keys:
        - executive_summary
        - main_objective
        - methodology
        - key_findings
        - results
        - limitations
        - conclusion
    """
    abstract_text = _find_section_text(text, "abstract")
    methodology_text = _find_section_text(text, "methodology")
    results_text = _find_section_text(text, "results")
    conclusion_text = _find_section_text(text, "conclusion")
    limitations_text = _find_section_text(text, "limitations")

    # Fallback: use top sentences from the full text if sections not found
    fallback_sentences = _extract_top_sentences(text, n=5)
    fallback = " ".join(fallback_sentences)

    # Build each summary section
    main_objective = (
        _extract_top_sentences(abstract_text, n=2)
        if abstract_text
        else _extract_top_sentences(text[:2000], n=2)
    )

    return {
        "executive_summary": abstract_text[:600] if abstract_text else fallback[:600],
        "main_objective": " ".join(main_objective) if main_objective else fallback[:300],
        "methodology": (
            " ".join(_extract_top_sentences(methodology_text, n=3))
            if methodology_text
            else "Methodology section not clearly identified. "
            + " ".join(_extract_top_sentences(text, n=2))
        ),
        "key_findings": (
            " ".join(_extract_top_sentences(results_text, n=3))
            if results_text
            else " ".join(_extract_top_sentences(text, n=3))
        ),
        "results": results_text[:500] if results_text else " ".join(
            _extract_top_sentences(text, n=2)
        ),
        "limitations": (
            limitations_text[:400]
            if limitations_text
            else _find_limitations_fallback(text)
        ),
        "conclusion": (
            " ".join(_extract_top_sentences(conclusion_text, n=2))
            if conclusion_text
            else " ".join(_extract_top_sentences(text[-1500:], n=2))
        ),
    }


def _find_limitations_fallback(text: str) -> str:
    """Search for limitation-related sentences anywhere in the paper."""
    limitation_pattern = re.compile(
        r"[^.]*\b(limitation|challenge|constraint|future work)[^.]*\.",
        re.IGNORECASE,
    )
    matches = limitation_pattern.findall(text)
    if matches:
        sentences = limitation_pattern.finditer(text)
        return " ".join(m.group(0) for m in list(sentences)[:3])
    return "No explicit limitations section found in this paper."


def extract_keywords(text: str, top_n: int = 15) -> list[str]:
    """
    Extract frequent meaningful terms from the paper text.

    Useful for quick topic overview and keyword search suggestions.
    """
    # Remove common stop words
    stop_words = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
        "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
        "this", "that", "these", "those", "it", "its", "we", "our", "they",
        "their", "as", "can", "which", "using", "used", "also", "have", "has",
        "not", "may", "such", "than", "into", "over", "between", "through",
    }

    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
    filtered = [w for w in words if w not in stop_words]
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(top_n)]
