"""
app.py
------
Streamlit dashboard for the AI Research Paper Assistant.

Run with: streamlit run app.py
"""

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on the Python path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.chunking import create_chunk_documents
from src.paper_compare import compare_papers, generate_comparison_summary
from src.pdf_loader import load_pdf, save_uploaded_pdf
from src.qa_engine import answer_question, detect_research_gaps, keyword_search
from src.summarizer import extract_keywords, generate_summary
from src.vector_store import VectorStore

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Paper Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAPERS_DIR = PROJECT_ROOT / "papers"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
PAPERS_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize Streamlit session variables on first load."""
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStore(CHROMA_DIR)
    if "paper_texts" not in st.session_state:
        # Cache full text in memory for summarization (keyed by paper_id)
        st.session_state.paper_texts: dict[str, str] = {}


init_session_state()
store: VectorStore = st.session_state.vector_store


# ---------------------------------------------------------------------------
# Helper: process and index a new PDF
# ---------------------------------------------------------------------------
def index_paper(pdf_path: Path) -> tuple[bool, str]:
    """
    Extract text, chunk, embed, and store a PDF in ChromaDB.

    Returns (success, message) tuple.
    """
    paper_id = pdf_path.name
    try:
        with st.spinner(f"Processing {paper_id}..."):
            text = load_pdf(pdf_path)
            st.session_state.paper_texts[paper_id] = text

            documents = create_chunk_documents(text, paper_id)
            count = store.add_documents(documents)

        return True, f"Indexed **{paper_id}** — {count} chunks stored."
    except Exception as exc:
        return False, f"Error processing {paper_id}: {exc}"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📄 Research Assistant")
    st.markdown("Upload and explore academic papers locally.")
    st.divider()

    # --- Upload section ---
    st.subheader("Upload PDF")
    uploaded_files = st.file_uploader(
        "Choose research paper(s)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload IEEE, ACM, or any research PDF.",
    )

    if uploaded_files:
        if st.button("Process & Index Papers", type="primary", use_container_width=True):
            for uploaded in uploaded_files:
                saved_path = save_uploaded_pdf(uploaded, PAPERS_DIR)
                success, message = index_paper(saved_path)
                if success:
                    st.success(message)
                else:
                    st.error(message)

    st.divider()

    # --- Paper selection ---
    available_papers = store.list_papers()
    st.subheader("Select Paper")
    selected_paper = st.selectbox(
        "Active paper",
        options=["All Papers"] + available_papers,
        help="Filter Q&A and search to one paper, or search all.",
    )

    paper_filter = None if selected_paper == "All Papers" else selected_paper

    # --- Stats ---
    if available_papers:
        st.divider()
        st.caption(f"**{len(available_papers)}** paper(s) indexed")
        total_chunks = store.get_chunk_count()
        st.caption(f"**{total_chunks}** total chunks in database")

        if paper_filter:
            paper_chunks = store.get_chunk_count(paper_filter)
            st.caption(f"**{paper_chunks}** chunks for selected paper")


# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
st.title("AI Research Paper Assistant")
st.markdown(
    "Upload research papers, get summaries, ask questions, compare papers, "
    "and discover research gaps — all running locally on your machine."
)

if not available_papers:
    st.info(
        "👈 Upload a PDF using the sidebar to get started. "
        "The system will extract text, create embeddings, and index the paper automatically."
    )
    st.stop()

# Tabs for each feature
tab_summary, tab_qa, tab_compare, tab_gaps, tab_search = st.tabs([
    "📋 Paper Summary",
    "💬 Ask Questions",
    "⚖️ Paper Comparison",
    "🔍 Research Gaps",
    "🔎 Keyword Search",
])

# ---------------------------------------------------------------------------
# Tab 1: Paper Summary
# ---------------------------------------------------------------------------
with tab_summary:
    st.subheader("Paper Summary")
    summary_paper = st.selectbox(
        "Select paper to summarize",
        options=available_papers,
        key="summary_paper_select",
    )

    if summary_paper and summary_paper in st.session_state.paper_texts:
        text = st.session_state.paper_texts[summary_paper]

        if st.button("Generate Summary", key="gen_summary_btn"):
            with st.spinner("Generating summary..."):
                summary = generate_summary(text)
                keywords = extract_keywords(text)

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Executive Summary")
                st.write(summary["executive_summary"])

                st.markdown("#### Main Objective")
                st.write(summary["main_objective"])

                st.markdown("#### Methodology")
                st.write(summary["methodology"])

            with col2:
                st.markdown("#### Key Findings")
                st.write(summary["key_findings"])

                st.markdown("#### Results")
                st.write(summary["results"])

                st.markdown("#### Limitations")
                st.write(summary["limitations"])

                st.markdown("#### Conclusion")
                st.write(summary["conclusion"])

            st.markdown("#### Top Keywords")
            st.write(", ".join(f"`{kw}`" for kw in keywords))
    else:
        st.warning(
            f"Text for **{summary_paper}** is not cached. "
            "Re-upload the paper to generate a summary."
        )

# ---------------------------------------------------------------------------
# Tab 2: Ask Questions
# ---------------------------------------------------------------------------
with tab_qa:
    st.subheader("Ask Questions About Your Papers")
    st.markdown(
        "Ask natural language questions — the system retrieves the most "
        "relevant sections from your papers and composes an answer."
    )

    example_questions = [
        "What dataset was used?",
        "What model achieved the best accuracy?",
        "What are the limitations?",
        "What methodology was used?",
        "What are the main contributions?",
    ]
    st.caption("Example questions:")
    example_cols = st.columns(len(example_questions))
    for col, example in zip(example_cols, example_questions):
        with col:
            if st.button(example, key=f"example_{example[:20]}"):
                st.session_state.qa_question = example
                st.rerun()

    question = st.text_input(
        "Your question",
        key="qa_question",
        placeholder='e.g., "What dataset was used?" or "What are the limitations?"',
    )

    if st.button("Get Answer", type="primary") and question:
        with st.spinner("Searching papers..."):
            result = answer_question(question, store, paper_id=paper_filter)

        confidence_color = {
            "High": "green",
            "Medium": "orange",
            "Low": "red",
        }
        st.markdown(
            f"**Confidence:** :{confidence_color[result['confidence']]}[{result['confidence']}]"
        )
        st.markdown("#### Answer")
        st.write(result["answer"])

        if result["sources"]:
            with st.expander("View source chunks"):
                for i, source in enumerate(result["sources"], 1):
                    st.markdown(
                        f"**Source {i}** (score: {source['score']}) — "
                        f"Paper: `{source['metadata'].get('paper_id', 'unknown')}`"
                    )
                    st.write(source["text"][:400])
                    st.divider()

# ---------------------------------------------------------------------------
# Tab 3: Paper Comparison
# ---------------------------------------------------------------------------
with tab_compare:
    st.subheader("Compare Multiple Papers")
    st.markdown("Select two or more papers to generate a side-by-side comparison.")

    papers_to_compare = st.multiselect(
        "Select papers to compare",
        options=available_papers,
        default=available_papers[:2] if len(available_papers) >= 2 else available_papers,
    )

    if st.button("Compare Papers", type="primary") and len(papers_to_compare) >= 1:
        paper_data = {
            pid: st.session_state.paper_texts[pid]
            for pid in papers_to_compare
            if pid in st.session_state.paper_texts
        }

        if not paper_data:
            st.error("Paper text not available. Please re-upload the papers.")
        else:
            with st.spinner("Building comparison..."):
                comparison_df = compare_papers(paper_data, store)
                narrative = generate_comparison_summary(comparison_df)

            st.markdown("#### Comparison Table")
            st.dataframe(comparison_df, use_container_width=True)

            st.markdown("#### Analysis")
            st.write(narrative)

# ---------------------------------------------------------------------------
# Tab 4: Research Gap Analysis
# ---------------------------------------------------------------------------
with tab_gaps:
    st.subheader("Research Gap Analysis")
    st.markdown(
        "Identify limitations, future work directions, and potential "
        "research opportunities in your papers."
    )

    gap_paper = st.selectbox(
        "Select paper",
        options=available_papers,
        key="gap_paper_select",
    )

    if st.button("Analyze Research Gaps", type="primary"):
        if gap_paper in st.session_state.paper_texts:
            text = st.session_state.paper_texts[gap_paper]
            with st.spinner("Analyzing gaps..."):
                gaps = detect_research_gaps(text, store, paper_id=gap_paper)

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Identified Limitations")
                st.write(gaps["limitations"])

                st.markdown("#### Future Work Mentioned")
                st.write(gaps["future_work"])

            with col2:
                st.markdown("#### Suggested Research Opportunities")
                st.write(gaps["research_opportunities"])
        else:
            st.warning("Paper text not cached. Please re-upload the paper.")

# ---------------------------------------------------------------------------
# Tab 5: Keyword Search
# ---------------------------------------------------------------------------
with tab_search:
    st.subheader("Keyword Search")
    st.markdown(
        "Search across your papers for specific topics, methods, or terms. "
        "Uses semantic search — related concepts are also found."
    )

    keyword = st.text_input(
        "Search keyword or topic",
        placeholder='e.g., "Transformer", "RAG", "fine-tuning", "reinforcement learning"',
    )

    n_results = st.slider("Number of results", min_value=3, max_value=15, value=8)

    if st.button("Search", type="primary") and keyword:
        with st.spinner(f"Searching for '{keyword}'..."):
            results = keyword_search(keyword, store, paper_id=paper_filter, n_results=n_results)

        if not results:
            st.warning("No results found. Try a different keyword.")
        else:
            st.success(f"Found {len(results)} relevant section(s)")
            for i, result in enumerate(results, 1):
                paper = result["metadata"].get("paper_id", "unknown")
                st.markdown(
                    f"**Result {i}** — Paper: `{paper}` | Score: {result['score']}"
                )
                st.write(result["text"])
                st.divider()
