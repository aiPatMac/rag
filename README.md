# PUT RAG Assistant

A modular **base implementation** of a **Retrieval-Augmented Generation (RAG)** system, designed as a foundational framework for the MLOps course at Poznan University of Technology.

This project establishes the core architecture for a flexible AI assistant that scrapes academic websites, processes content, and enables natural language querying. It is built with modularity in mind, allowing seamless switching between **Local LLMs (Ollama)** and **Remote APIs (OpenAI)**, as well as interchangeable components for vector storage and memory management via simple environment configuration. While functional, this version serves as a baseline for further enhancements, pipeline hardening, and feature expansion.

---

## Key Features

* **Hybrid Model Support:** Seamlessly switch between local models (via **Ollama**) and remote models (**OpenAI GPT-4o**).
* **Modular Vector Store:** Supports **ChromaDB** running locally (file-based) or remotely (client-server).
* **Pluggable Memory:** Uses in-memory storage for simple tests or **Redis** for persistent conversation history.
* **Automated Data Pipeline:** End-to-end pipeline for scraping, chunking, embedding, and indexing data.
* **Dual Interface:** Interact via a robust **CLI** or a user-friendly **Streamlit Web UI**.
* **Strict Configuration Validation:** The system self-checks the environment on startup to prevent runtime errors.

---

## Tech Stack

* **Framework:** [LangChain](https://www.langchain.com/)
* **LLM Providers:** [Ollama](https://ollama.com/) (Local), [OpenAI](https://openai.com/) (Remote)
* **Vector Database:** [ChromaDB](https://www.trychroma.com/)
* **Memory:** Redis
* **Embeddings:** HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)
* **Frontend:** Streamlit

---

## Getting Started

### 1. Prerequisites

* Python 3.10+
* [Docker](https://www.docker.com/) (optional, for running Redis/Chroma remotely)
* [Ollama](https://ollama.com/) (if running local models)

### 2. Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/your-username/put-mlops-rag.git
cd put-mlops-rag

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt

```

### 3. Configuration (.env)

Copy the example environment file and configure your settings:

```bash
cp .env.example .env

```

Open `.env` and adjust the settings. The key switches are:

* **`ACTIVE_MODEL_TYPE`**: `local` (Ollama) or `remote` (OpenAI).
* **`ACTIVE_VECTORSTORE_TYPE`**: `local` (File) or `remote` (Docker/Server).
* **`ACTIVE_MEMORY_TYPE`**: `local` (RAM) or `remote` (Redis).

**Example Local Setup (Ollama + Local Chroma):**

```ini
ACTIVE_MODEL_TYPE=local
LOCAL_PROVIDER=ollama
LOCAL_MODEL_NAME=llama3

ACTIVE_VECTORSTORE_TYPE=local
VECTORSTORE_PROVIDER=chroma

ACTIVE_MEMORY_TYPE=local

```

**Example Remote Setup (GPT-4 + Remote Chroma + Redis):**

```ini
ACTIVE_MODEL_TYPE=remote
REMOTE_PROVIDER=openai
OPENAI_MODEL_NAME=gpt-4o
OPENAI_API_KEY=sk-proj-...

ACTIVE_VECTORSTORE_TYPE=remote
VECTORSTORE_PROVIDER=chroma
CHROMA_SERVER_HOST=localhost
CHROMA_SERVER_PORT=8000

ACTIVE_MEMORY_TYPE=remote
REDIS_URL=redis://localhost:6379/0

```

---

## Usage

### 1. Run the Data Pipeline

Before chatting, you must ingest the data. The system will scrape the target URLs defined in `.env`, chunk the text, and populate the vector database.

```bash
python main.py

```

*Note: The system automatically checks if data exists on startup. If not, it runs the pipeline for you.*

### 2. Run Diagnostics (Optional)

Verify your connections to the LLM, Vector DB, and Redis.

```bash
python main.py --test

```

### 3. Start the Assistant

You can run the assistant in two modes:

**Command Line Interface (CLI):**

```bash
python main.py

```

**Web Interface (Streamlit):**

```bash
python main.py --web

```

---

## Docker Setup (TO BE IMPLEMENTED)

## Project Structure

```text
.
├── data/                   # Storage for raw text, chunks, and local ChromaDB
├── src/
│   ├── config.py           # Configuration loader & validation logic
│   ├── main.py             # Entry point
│   ├── db/                 # Data Pipeline
│   │   ├── ingest.py       # Web Scraper
│   │   ├── chunker.py      # Text Splitter
│   │   ├── pipeline.py     # Pipeline Orchestrator
│   │   └── vectorstore/    # Vector Store Modules (Base, Chroma, Factory)
│   ├── memory/             # Chat History (Redis/Local)
│   ├── model/              # LLM Loader (Ollama/OpenAI)
│   ├── rag/                # RAG Engine & Chain Logic
│   └── frontend/           # Streamlit App
├── .env.example            # Environment template
└── requirements.txt        # Python dependencies

```

---

## Testing

The repository includes unit tests for database connectivity and model response.

```bash
# Run DB and Model connection tests
python tests/test_db.py
python tests/test_model.py

```

## Future Roadmap & Improvements

This project is an evolving baseline. The following steps outline the plan to transition from a prototype to a robust, production-grade system:

### Data Pipeline & Versioning

* **Current State:** The current pipeline is naive; it simply checks if a directory is empty to decide whether to run ingestion or chunking. Updating data requires manually deleting folders.
* **Plan:** Implement tools to track dataset changes. Move toward **incremental indexing**—hashing content to only process new or modified pages rather than re-running the full pipeline every time.

### Advanced Chunking & Context

* **Current State:** Standard fixed-size chunking often splits cohesive context in the middle of a web page, leading to information loss or incoherent retrieval.
* **Plan:** Investigate **Semantic Chunking** or recursive character splitting with smarter boundaries. Additionally, utilize a "Summary-Index" approach where an LLM summarizes a page first for retrieval, linking back to the full text for generation.

### Smarter Ingestion Strategies

* **Current State:** The crawler relies purely on recursion depth (`MAX_DEPTH`), which can capture low-quality or irrelevant pages.
* **Plan:** Implement content assessment heuristics to filter out low-value pages (navbars, footers, empty directories) before they enter the knowledge base.

### RAG Engine & Agents

* **Current State:** A linear retrieval chain without tool usage.
* **Plan:** Extend the `PromptManager` and engine to utilize **LangChain Tools** and **Agentic workflows**. The model should be able to decide when to search the vector DB, or when to rely on internal knowledge.
* **Embeddings:** Benchmark and support additional embedding models (e.g., OpenAI Embeddings, Cohere) to improve retrieval accuracy.

### Frontend & UX (Streamlit)

* **Dynamic Settings:** Move RAG parameters (Temperature, Top-K retrieval) from `.env` to the Streamlit sidebar, allowing users to experiment with settings in real-time.
* **Knowledge Base Management:** Add a UI for **File Uploads** (PDF/TXT) alongside URL scraping. Allow users to view, manage, and delete indexed documents directly from the frontend.

### DevOps & Architecture

* **Remote Validation:** Further stress-testing of remote **ChromaDB** and **Redis** configurations to ensure latency and authentication stability in distributed environments.
* **Containerization:** Create a `Dockerfile` for the application logic itself to enable one-click deployment of the full stack.
* **Model Agnosticism:** Abstract the provider layer further to support **Anthropic (Claude)**, **Google (VertexAI)**, and **Azure OpenAI** in the future.