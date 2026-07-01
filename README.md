# Conversational SHL Assessment Recommender

A state-of-the-art Conversational SHL Assessment Recommender built with a FastAPI backend and a hybrid RAG system (FAISS + BM25). The system is designed to converse with users and recommend official SHL Individual Test Solutions ONLY. It strictly rejects competitor assessments, legal compliance queries, general career advice, and prompt injection attempts.

---

## 1. System Architecture

```mermaid
graph TD
    User([User Client]) -->|POST /chat| API[FastAPI Server]
    API -->|1. Safety Check| Guard[Guardrails Agent]
    Guard -->|If Unsafe| Refusal[Refusal Reply]
    Guard -->|If Safe| Classify[Intent Classifier]
    Classify -->|2. Detect Intent| Route{Intent Router}
    
    Route -->|comparison| Compare[Comparison Agent]
    Route -->|clarification| Clarify[State / Clarify Agent]
    Route -->|recommendation / refinement| RAG[Hybrid Retriever]
    
    RAG -->|BM25| KeySearch[Keyword Index]
    RAG -->|FAISS| VecSearch[Vector Index]
    KeySearch --> Combined[Hybrid Score Combiner]
    VecSearch --> Combined
    Combined --> Rerank[State-Aware Reranker]
    
    Rerank --> Validate[Validation Loop]
    Validate -->|Fail| Retry[Query Expansion Retry]
    Retry --> RAG
    Validate -->|Pass| Recommender[Recommender Agent]
    
    Recommender -->|Generate Response| LLM[gpt-4o-mini]
    Compare -->|Generate Response| LLM
    Clarify -->|Generate Response| LLM
    
    LLM --> Response[JSON ChatResponse]
    Response --> User
```

---

## 2. Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor Recruiter as Recruiter / Manager
    participant API as FastAPI /chat Endpoint
    participant Guard as Guardrails & Intent Classifier
    participant Retriever as Hybrid Retriever (BM25 + FAISS)
    participant Recommender as Recommender Agent
    participant LLM as OpenAI gpt-4o-mini

    Recruiter->>API: POST /chat {messages}
    API->>Guard: check_safety() & classify()
    alt Query is unsafe or off-topic
        Guard-->>API: returns unsafe (refusal message)
        API-->>Recruiter: ChatResponse { reply: "refusal", recommendations: null }
    else Query is safe & recommendation intent
        API->>Retriever: retrieve_hybrid() & rerank()
        Retriever-->>API: returns ranked candidate assessments
        API->>API: Validate candidates (URLs, duplicates, count)
        Note over API: If validation fails, retry with expanded terms
        API->>Recommender: get_reply(state, validated_candidates)
        Recommender->>LLM: request with prompt & retrieved docs
        LLM-->>Recommender: returns conversational reply + markdown table
        API-->>Recruiter: ChatResponse { reply, recommendations, end_of_conversation }
    end
```

---

## 3. Project Structure

```
project/ (workspace root)
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI application server
│   ├── routes.py        # API endpoint definitions (/health, /chat)
│   └── schemas.py       # Pydantic schemas (strictly matching requirements)
├── agent/
│   ├── __init__.py
│   ├── classifier.py    # Intent classifier agent
│   ├── retriever.py     # BM25 + FAISS Hybrid RAG Retriever
│   ├── recommend.py     # State reconstruction & recommendation agent
│   ├── compare.py       # Catalog-grounded comparison agent
│   ├── guardrails.py    # Safety guardrails
│   └── prompts.py       # LLM prompt templates
├── catalog/
│   ├── __init__.py
│   ├── scraper.py       # Scrapes/copies raw database
│   ├── clean.py         # Cleans and normalizes fields
│   └── catalog.json     # Cleaned dataset (scraped and normalized)
├── vectorstore/
│   ├── __init__.py
│   ├── build_index.py   # Builds FAISS vector index from catalog
│   └── faiss.index      # Saved FAISS index
├── tests/
│   ├── __init__.py
│   ├── test_endpoints.py # Endpoint tests
│   ├── test_agent.py     # Agent tests
│   └── test_retriever.py # Retriever unit tests
├── requirements.txt     # Dependencies
├── Dockerfile           # Multi-stage production docker build
├── render.yaml          # Render deployment descriptor
└── README.md            # Documentation
```

---

## 4. Installation & Getting Started

### Prerequisites
- Python 3.10+
- OpenAI API Key (set as environment variable `OPENAI_API_KEY`)

### Setup Environment
1. Clone or copy the project files to your machine.
2. Initialize virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate      # Windows
   source .venv/bin/activate    # macOS/Linux
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Run Build Ingestion Pipeline
Before running the application, you must run the catalog scraper, clean script, and vector store builder:
```bash
# 1. Scrape catalog raw data
python catalog/scraper.py

# 2. Clean and normalize data (produces catalog.json)
python catalog/clean.py

# 3. Build FAISS index (downloads model and creates faiss.index)
python vectorstore/build_index.py
```

### Run Locally
To run the server locally:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
The server will start on `http://localhost:8000`. You can access documentation at `http://localhost:8000/docs`.

---

## 5. API Documentation

### 1. Health Check
- **Endpoint**: `GET /health`
- **Response**:
  ```json
  {
    "status": "ok"
  }
  ```

### 2. Chat Endpoint
- **Endpoint**: `POST /chat`
- **Request Body**:
  ```json
  {
    "messages": [
      {
        "role": "user",
        "content": "I am hiring a senior Python software engineer. What assessment battery should I use?"
      }
    ]
  }
  ```
- **Response Body**:
  ```json
  {
    "reply": "Here is the recommended assessment battery for a senior Python software engineer...\n\n| # | Name | Test Type | Keys | Duration | Languages | URL |\n|---|------|-----------|------|----------|-----------|-----|\n| 1 | Python (New) | K | Knowledge & Skills | 10 minutes | English (USA) | <https://www.shl.com/products/product-catalog/view/python-new/> |",
    "recommendations": [
      {
        "name": "Python (New)",
        "url": "https://www.shl.com/products/product-catalog/view/python-new/",
        "test_type": "K"
      }
    ],
    "end_of_conversation": false
  }
  ```

---

## 6. Running Tests

To run the unit and conversation tests:
```bash
pytest
```
This will run all tests in the `tests/` directory verifying:
- FastAPI endpoints `/health` and `/chat`
- Intent classification fallback logic
- Safety guardrails (blocking off-topic requests and prompt injections)
- State reconstruction from conversation logs
- Reranking and validation mechanics
