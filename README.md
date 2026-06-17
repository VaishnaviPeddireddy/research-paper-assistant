# AI Research Paper Assistant

An AI-powered research assistant that helps researchers, students, and engineers understand academic papers faster. Upload PDFs, get summaries, ask questions, compare papers, and discover research gaps — all running locally on your machine.

**No paid APIs. No cloud dependencies. Under 1GB total storage.**

---

## Features

| Feature | Description |
|---------|-------------|
| **PDF Upload** | Upload IEEE, ACM, or any research PDF |
| **Paper Summary** | Executive summary, methodology, findings, limitations |
| **Ask Questions** | Natural language Q&A via semantic retrieval |
| **Paper Comparison** | Side-by-side comparison of methodologies, datasets, results |
| **Research Gaps** | Identify limitations and future work opportunities |
| **Keyword Search** | Semantic search across all indexed papers |

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Python, LangChain |
| Vector DB | ChromaDB (local) |
| Embeddings | `all-MiniLM-L6-v2` (~80MB, CPU-only) |
| PDF Parsing | PyPDF |
| Frontend | Streamlit |
| LLM | Rule-based summarization + retrieval-only answers |

---

## Project Structure

```text
research-paper-assistant/
├── app.py                  # Streamlit dashboard
├── requirements.txt
├── README.md
├── papers/                 # Uploaded PDFs stored here
├── chroma_db/              # ChromaDB vector storage
└── src/
    ├── pdf_loader.py       # PDF text extraction
    ├── chunking.py         # Text splitting (500–800 chars)
    ├── embeddings.py       # Sentence Transformers embeddings
    ├── vector_store.py     # ChromaDB storage & retrieval
    ├── summarizer.py       # Rule-based summarization
    ├── paper_compare.py    # Multi-paper comparison
    └── qa_engine.py        # Question answering engine
```

---

## Installation

### 1. Clone or download the project

```bash
cd research-paper-assistant
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** On first run, the embedding model (`all-MiniLM-L6-v2`, ~80MB) will be downloaded automatically from Hugging Face.

---

## How to Run

See **[RUNNING.md](RUNNING.md)** for a full beginner-friendly step-by-step guide.

**Quick start:**

```bash
cd research-paper-assistant
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

### Workflow

1. **Upload** a research paper PDF via the sidebar
2. Click **Process & Index Papers** — text is extracted, chunked, and embedded
3. Use the tabs to **summarize**, **ask questions**, **compare**, or **search**

---

## Example Questions

- "What dataset was used?"
- "What model achieved the best accuracy?"
- "What are the limitations?"
- "What methodology was used?"
- "What are the main contributions?"

---

## Architecture

```text
PDF Upload
    ↓
Text Extraction (PyPDF)
    ↓
Chunking (LangChain, 500–800 chars)
    ↓
Embeddings (all-MiniLM-L6-v2)
    ↓
ChromaDB (local vector store)
    ↓
Semantic Retrieval
    ↓
Rule-based Summarization / Q&A
    ↓
Streamlit Dashboard
```

---

## Storage Usage

| Component | Size |
|-----------|------|
| Python packages | ~500MB |
| Embedding model | ~80MB |
| ChromaDB | Few MB |
| Research papers | 10–50MB |
| **Total** | **< 1GB** |

---

## Resume Bullet

> Built an AI Research Paper Assistant that extracts, indexes, summarizes, and compares academic papers using semantic search and vector embeddings, enabling researchers to explore methodologies, datasets, results, and research gaps through an interactive question-answering interface.

---

## Future Improvements

- Multi-paper literature review generation
- Citation extraction
- Automatic bibliography creation
- Research trend visualization
- Paper recommendation engine
- Local LLM integration (Hugging Face models < 500MB)
- Research collaboration workspace

---

## License

MIT — free to use for learning, research, and portfolio projects.
