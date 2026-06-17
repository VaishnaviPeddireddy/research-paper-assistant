"""
paper_compare.py
----------------
Compare multiple research papers side by side.

Extracts objective, dataset, methods, results, and limitations
from each paper and builds a comparison table for the dashboard.
"""

import re

import pandas as pd

from src.summarizer import generate_summary
from src.vector_store import VectorStore


# Patterns to extract specific comparison dimensions
DATASET_PATTERNS = [
    r"(?:dataset|benchmark|corpus)(?:s)?(?:\s+(?:used|employed|utilized))?\s*[:\-]?\s*([^.]{10,120})",
    r"(?:trained|evaluated|tested)\s+on\s+(?:the\s+)?([^.]{10,100})",
    r"\b(CIFAR-?\d+|ImageNet|MNIST|GLUE|SQuAD|MS\s+COCO|WikiText|PubMed|CoNLL[^.]{0,30})\b",
]

METHOD_PATTERNS = [
    r"\b(Transformer|BERT|GPT|LSTM|CNN|ResNet|ViT|RNN|GAN|VAE|Random Forest|SVM|XGBoost)\b",
    r"\b(reinforcement learning|supervised learning|unsupervised learning|fine-?tuning|transfer learning)\b",
    r"\b(RAG|retrieval-?augmented|attention mechanism|graph neural network|GNN)\b",
]

RESULT_PATTERNS = [
    r"(?:achieved|obtained|reached|reported)\s+(?:an?\s+)?(?:accuracy|F1|score|performance)\s+of\s+([\d.]+%?)",
    r"(?:accuracy|F1-?score|BLEU|ROUGE|mAP)\s*(?:of|=|:)\s*([\d.]+%?)",
    r"(?:outperforms?|beats?|surpasses?)\s+(?:the\s+)?(?:state-?of-?the-?art|baseline|previous)\s+([^.]{5,80})",
]


def _extract_with_patterns(text: str, patterns: list[str], default: str = "Not found") -> str:
    """Try each regex pattern and return the first match found."""
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1 if match.lastindex else 0).strip()
    return default


def _extract_via_search(store: VectorStore, paper_id: str, query: str) -> str:
    """Use semantic search to find relevant text for a comparison field."""
    results = store.search(query, n_results=2, paper_id=paper_id)
    if results:
        return results[0]["text"][:300]
    return "Not found"


def extract_paper_profile(
    paper_id: str,
    text: str,
    store: VectorStore | None = None,
) -> dict[str, str]:
    """
    Build a structured profile of one paper for comparison.

    Args:
        paper_id: Paper identifier (filename).
        text: Full paper text.
        store: Optional vector store for semantic extraction.

    Returns:
        Dict with comparison fields.
    """
    summary = generate_summary(text)

    dataset = _extract_with_patterns(text, DATASET_PATTERNS)
    methods = _extract_with_patterns(text, METHOD_PATTERNS)
    results = _extract_with_patterns(text, RESULT_PATTERNS)

    # Use semantic search as fallback for missing fields
    if store and dataset == "Not found":
        dataset = _extract_via_search(store, paper_id, "What dataset was used?")
    if store and methods == "Not found":
        methods = _extract_via_search(store, paper_id, "What methods or models were used?")
    if store and results == "Not found":
        results = _extract_via_search(store, paper_id, "What were the main results?")

    return {
        "Paper": paper_id,
        "Objective": summary["main_objective"][:200],
        "Dataset": dataset[:150],
        "Methods": methods[:150],
        "Results": results[:150] if results != "Not found" else summary["key_findings"][:150],
        "Limitations": summary["limitations"][:150],
    }


def compare_papers(
    paper_data: dict[str, str],
    store: VectorStore | None = None,
) -> pd.DataFrame:
    """
    Compare multiple papers and return a side-by-side DataFrame.

    Args:
        paper_data: Dict mapping paper_id -> full text.
        store: Optional vector store for enhanced extraction.

    Returns:
        Pandas DataFrame with papers as rows and fields as columns.
    """
    profiles = [
        extract_paper_profile(paper_id, text, store)
        for paper_id, text in paper_data.items()
    ]
    return pd.DataFrame(profiles)


def generate_comparison_summary(df: pd.DataFrame) -> str:
    """
    Generate a brief narrative comparing the papers in the table.

    Highlights differences in methods and datasets.
    """
    if df.empty:
        return "No papers to compare."

    lines = [f"Comparing {len(df)} paper(s):\n"]

    methods = df["Methods"].tolist()
    datasets = df["Dataset"].tolist()

    unique_methods = set(m for m in methods if m != "Not found")
    unique_datasets = set(d for d in datasets if d != "Not found")

    if len(unique_methods) > 1:
        lines.append(
            f"• Different methods detected: {', '.join(list(unique_methods)[:4])}"
        )
    elif unique_methods:
        lines.append(f"• Common approach: {list(unique_methods)[0]}")

    if len(unique_datasets) > 1:
        lines.append(
            f"• Different datasets used: {', '.join(list(unique_datasets)[:4])}"
        )
    elif unique_datasets:
        lines.append(f"• Dataset: {list(unique_datasets)[0]}")

    return "\n".join(lines)
