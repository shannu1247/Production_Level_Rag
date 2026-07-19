
# 🚀 Production-Level RAG

A **production-grade** Retrieval-Augmented Generation (RAG) system — not just a notebook demo, but a real application with an API layer, authentication, rate limiting, evaluation pipeline, comprehensive tests, structured logging, and Docker deployment.

Upload documents (PDF, DOCX, TXT), ask questions, and get answers grounded in your documents — with citations, not hallucinations.

---

## ✨ What Makes This "Production-Level"?

Most RAG tutorials stop at "it works in a notebook." This project goes further:

| Production Concern | Implementation |
|---|---|
| **API Layer** | FastAPI REST API with versioned endpoints (`/api/v1/...`) |
| **Authentication** | API key auth via `X-API-Key` header |
| **Rate Limiting** | Sliding window rate limiter (60 req/min default) |
| **Error Handling** | Custom exception hierarchy with structured error responses |
| **Logging** | Structured logging (JSON mode for production), separate error logs, log rotation |
| **Evaluation** | RAGAS-based pipeline measuring faithfulness, relevancy, precision, recall |
| **Testing** | Unit tests + integration tests with pytest |
| **Containerization** | Dockerfile + Docker Compose with health checks |
| **Input Validation** | File type/size limits, query length validation (Pydantic v2) |
| **Retry Logic** | Exponential backoff on LLM API calls |
| **Observability** | Per-step timing metrics (retrieval, reranking, generation) |
| **Git Hygiene** | No binaries, no secrets, no generated files in version control |

---

## 🏗️ Architecture

```
User (Streamlit UI or REST API)
        │
        ▼
  Document Upload ──→ Loader (PDF/DOCX/TXT)
        │                    │
        │                    ▼
        │              Text Chunking
        │                    │
        │                    ▼
        │           Embeddings (Cohere)
        │                    │
        │                    ▼
        │              ChromaDB (store)
        │
  Ask Question ──→ Hybrid Retrieval
                    ├── Vector Search (semantic)
                    └── BM25 Search (keyword)
                         │
                         ▼
                   Cross-Encoder Reranker
                         │
                         ▼
                    Context Builder
                         │
                         ▼
                    Prompt Template
                         │
                         ▼
                     Gemini LLM
                         │
                         ▼
                 Answer + Citations + Metrics
```

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| **Document Loaders** | PyPDF, python-docx, plain text |
| **Chunking** | Recursive text splitter (LangChain) |
| **Embeddings** | `embed-english-v3.0` (Cohere) |
| **Vector Database** | ChromaDB (persistent, local) |
| **Keyword Search** | BM25 (rank-bm25) |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **LLM** | `gemini-3.5-flash` (Google Gemini) |
| **API Framework** | FastAPI + Uvicorn |
| **Frontend** | Streamlit |
| **Evaluation** | RAGAS + custom fallback metrics |
| **Testing** | pytest |
| **Logging** | Loguru (structured JSON support) |
| **Containerization** | Docker + Docker Compose |
| **Language** | Python 3.11+ |

---

## 📂 Project Structure

```
PRODUCTION_LEVEL_RAG/
├── app/                          # Core application package
│   ├── api/                        # FastAPI REST API
│   │   ├── server.py                 # API endpoints & middleware
│   │   ├── auth.py                   # API key authentication
│   │   ├── rate_limiter.py           # Sliding window rate limiter
│   │   └── schemas.py                # Pydantic request/response models
│   ├── chunking/                   # Text splitting logic
│   │   └── text_splitter.py
│   ├── config/                     # Centralized settings
│   │   └── settings.py
│   ├── embeddings/                 # Embedding generation (Cohere)
│   │   ├── base_embedding.py
│   │   ├── cohere_embedding.py
│   │   └── embedding_factory.py
│   ├── evaluation/                 # Evaluation pipeline
│   │   ├── evaluator.py              # RAGAS metrics evaluation
│   │   ├── dataset_generator.py      # Synthetic Q&A dataset generation
│   │   └── run_evaluation.py         # CLI to run evaluations
│   ├── llm/                        # LLM integration (Gemini)
│   │   ├── base_llm.py
│   │   ├── gemini_llm.py             # With retry + exponential backoff
│   │   └── llm_factory.py
│   ├── loaders/                    # Document loaders (PDF, DOCX, TXT)
│   │   ├── base_loader.py
│   │   ├── pdf_loader.py
│   │   ├── docx_loader.py
│   │   ├── txt_loader.py
│   │   └── loader_factory.py
│   ├── models/                     # Pydantic data models
│   │   ├── citation.py
│   │   └── response.py
│   ├── prompts/                    # Prompt templates
│   │   └── rag_prompt.py
│   ├── reranker/                   # Cross-encoder reranking
│   │   ├── base_reranker.py
│   │   ├── cross_encoder_reranker.py
│   │   └── reranker_factory.py
│   ├── retriever/                  # Hybrid retrieval (vector + BM25)
│   │   ├── base_retriever.py
│   │   ├── vector_retriever.py
│   │   ├── bm25_retriever.py
│   │   ├── hybrid_retriever.py
│   │   └── retrieval_factory.py
│   ├── services/                   # Business logic / orchestration
│   │   ├── rag_service.py            # Main RAG pipeline
│   │   ├── indexing_service.py       # Document indexing pipeline
│   │   ├── citation_service.py
│   │   ├── context_builder.py
│   │   └── app_state_service.py
│   ├── ui/                         # Streamlit UI components
│   │   ├── chat.py
│   │   ├── sidebar.py
│   │   └── document_panel.py
│   ├── utils/                      # Shared utilities
│   │   ├── logger.py                 # Structured logging configuration
│   │   └── id_generator.py
│   ├── vectorstore/                # ChromaDB integration
│   │   ├── base_vectorstore.py
│   │   ├── chroma_store.py
│   │   └── vectorstore_factory.py
│   └── exceptions.py              # Custom exception hierarchy
├── tests/                         # Test suite
│   ├── conftest.py                  # Shared fixtures
│   ├── unit/                        # Unit tests
│   │   ├── test_text_splitter.py
│   │   ├── test_context_builder.py
│   │   ├── test_citation_service.py
│   │   ├── test_id_generator.py
│   │   └── test_loaders.py
│   └── integration/                 # Integration tests
│       ├── test_rag_service.py
│       └── test_api.py
├── .env                           # API keys (not in git!)
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── streamlit_app.py               # Streamlit app entry point
├── pyproject.toml
├── requirements.txt
└── README.md
```

> **Note:** `chroma_db/`, `logs/`, `data/raw/`, `reports/`, and `evaluation/datasets/` are generated at runtime and excluded from version control via `.gitignore`.

---

## ⚙️ Installation

### Prerequisites
- Python 3.11+
- [Gemini API key](https://aistudio.google.com/)
- [Cohere API key](https://dashboard.cohere.com/)

### Setup

```bash
# 1. Clone the repository
git clone https://github.com/kunalnishad115/PRODUCTION_LEVEL_RAG.git
cd PRODUCTION_LEVEL_RAG

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
# Create a .env file in the project root:
cat > .env << EOF
GEMINI_API_KEY=your_gemini_api_key_here
COHERE_API_KEY=your_cohere_api_key_here

# Optional: API authentication (comma-separated keys)
RAG_API_KEYS=your-api-key-1,your-api-key-2

# Optional: Customize settings
# LOG_FORMAT=json
# LOG_LEVEL=INFO
# RATE_LIMIT_PER_MINUTE=60
# MAX_UPLOAD_SIZE_MB=50
EOF
```

---

## 🚀 Running the App

### Option 1: Streamlit UI (interactive)
```bash
streamlit run streamlit_app.py
# Opens at http://localhost:8501
```

### Option 2: FastAPI REST API (programmatic)
```bash
uvicorn app.api.server:app --reload
# API docs at http://localhost:8000/docs
```

### Option 3: Docker (containerized)
```bash
docker compose up
# Streamlit: http://localhost:8501
# API: http://localhost:8000/docs
```

---

## 📡 API Reference

All endpoints are under `/api/v1/`. Protected endpoints require the `X-API-Key` header (when `RAG_API_KEYS` is configured).

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/v1/health` | ❌ | Health check — returns component status |
| `POST` | `/api/v1/query` | ✅ | Ask a question about indexed documents |
| `POST` | `/api/v1/documents/upload` | ✅ | Upload and index a document |
| `GET` | `/api/v1/documents` | ✅ | List indexed documents |
| `DELETE` | `/api/v1/documents` | ✅ | Clear all indexed documents |

### Example: Query via API

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{"question": "What is machine learning?"}'
```

**Response:**
```json
{
  "answer": "Machine learning is a subset of AI...",
  "citations": [
    {"source": "ml_guide.pdf", "page": 3}
  ],
  "metrics": {
    "retrieval_time_ms": 120.5,
    "rerank_time_ms": 85.3,
    "generation_time_ms": 450.2,
    "total_time_ms": 680.1,
    "chunks_retrieved": 15,
    "chunks_after_rerank": 5
  }
}
```

Interactive API docs are available at `/docs` (Swagger UI) and `/redoc`.

---

## 🧪 Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run only unit tests
pytest tests/unit/ -v

# Run only integration tests
pytest tests/integration/ -v

# Run with coverage report
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## 📊 Evaluation Pipeline

Measure your RAG pipeline's quality using RAGAS metrics:

```bash
# Generate a synthetic evaluation dataset from indexed documents
python -m app.evaluation.dataset_generator --num-samples 10

# Run evaluation on the generated dataset
python -m app.evaluation.run_evaluation

# Or generate + evaluate in one step
python -m app.evaluation.run_evaluation --generate --num-samples 10

# Use a custom dataset
python -m app.evaluation.run_evaluation --dataset path/to/your/dataset.json
```

### Metrics Measured:

| Metric | What It Measures |
|---|---|
| **Faithfulness** | Does the answer stick to the retrieved context? (No hallucination) |
| **Answer Relevancy** | Is the answer relevant to the question asked? |
| **Context Precision** | Are the retrieved chunks actually relevant to the question? |
| **Context Recall** | Did retrieval find ALL the relevant chunks? |

Reports are saved to `reports/evaluation_report.json`.

---

## 📊 Why Hybrid Retrieval?

- **Vector search** captures semantic meaning — great for paraphrased or conceptual questions
- **BM25** captures exact keyword matches — great for names, numbers, and specific terms
- Combining both, followed by cross-encoder reranking, consistently improves retrieval accuracy over either method alone

---

## 🔮 Future Improvements

- [ ] Add caching layer (Redis) for repeated queries
- [ ] OpenTelemetry tracing for distributed observability
- [ ] CI/CD pipeline (GitHub Actions)
- [ ] Multi-user session isolation
- [ ] Load testing and benchmarks
- [ ] Streaming responses for long answers

---

## 🙏 Acknowledgements

Inspired by a RAG project ideas video by [Aishwarya Srinivasan](https://www.linkedin.com/in/aishwarya-srinivasan), whose explanation made this concept approachable enough to build end-to-end.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 📬 Contact

Built by **Kunal Nishad**
🔗 GitHub: [kunalnishad115](https://github.com/kunalnishad115)

If you found this useful, consider ⭐ starring the repo!
