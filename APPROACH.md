# Technical Approach Document: Conversational SHL Assessment Recommender

This document details the architecture, design choices, retrieval mechanics, prompt engineering, validation framework, and engineering tradeoffs of the Conversational SHL Assessment Recommender.

---

## 1. System Architecture

The project is structured following **Clean Architecture** principles to separate core agent reasoning, data retrieval, and data ingestion from the delivery mechanism (FastAPI):

- **Data Ingestion & Extraction Layer (`catalog/`)**: Handles the acquisition, cleaning, and normalization of the SHL Individual Test Solutions dataset.
- **Vector Database & Embeddings Layer (`vectorstore/`)**: Encodes normalized text metadata of catalog products and stores them in a fast vector search database.
- **RAG & Retrieval Layer (`agent/retriever.py`)**: Implements dual-retrieval (BM25 keyword search + FAISS similarity search) combined through normalization and a weighted hybrid score, followed by state-aware reranking.
- **Agent Intelligence Layer (`agent/`)**: Houses intent classification, guardrail validation, conversation state extraction, and response generation modules.
- **Presentation & API Layer (`app/`)**: Formulates strict Pydantic schemas and endpoints (`GET /health`, `POST /chat`). The API is stateless, meaning the backend does not persist user sessions; rather, the entire conversation history is passed in each request, and the state is reconstructed on the fly.

---

## 2. Hybrid Retrieval (RAG) System

To solve the limitations of vector-only search (which struggles with exact keyword matching like specific programming languages or framework versions) and keyword-only search (which struggles with semantic intent and synonyms), the system implements a **Hybrid Retrieval** pipeline:

```
                  +-----------------------------------+
                  |            User Query             |
                  +-----------------------------------+
                                    |
                    +---------------+---------------+
                    |                               |
                    v                               v
         +--------------------+           +--------------------+
         |    FAISS Vector    |           |    BM25 Keyword    |
         |  Similarity Search |           |       Search       |
         +--------------------+           +--------------------+
                    |                               |
                    v                               v
         +--------------------+           +--------------------+
         |   Scores ([-1,1])  |           |   Scores ([0,inf]) |
         +--------------------+           +--------------------+
                    |                               |
                    v                               v
         +--------------------+           +--------------------+
         |   Normalized 0-1   |           |   Normalized 0-1   |
         +--------------------+           +--------------------+
                    |                               |
                    +---------------+---------------+
                                    |
                                    v
                       +-------------------------+
                       |   Weighted Score Sum    |
                       | (0.6*FAISS + 0.4*BM25)  |
                       +-------------------------+
                                    |
                                    v
                       +-------------------------+
                       |      Custom State       |
                       |        Reranker         |
                       +-------------------------+
                                    |
                                    v
                       +-------------------------+
                       | Validated Candidate list|
                       +-------------------------+
```

1. **FAISS Vector Search**: Encodes the query using `SentenceTransformer("BAAI/bge-small-en-v1.5")` (dimension 384) and performs cosine similarity search. Scores are normalized between 0 and 1.
2. **BM25 Search**: Evaluates exact term frequencies (e.g. "java", "python", "spanish"). Scores are normalized between 0 and 1.
3. **Hybrid Combination**: Candidate sets from both retrievers are merged using a weighted sum of normalized scores: `hybrid_score = 0.6 * faiss_norm + 0.4 * bm25_norm`.
4. **State-Aware Reranking**: Boosts or penalizes candidates based on:
   - Target languages (e.g. excluding or heavily penalizing a test that does not support the requested language).
   - Test type match (cognitive `A`, personality `P`, knowledge/skills `K`).
   - Job role keyword matching.

---

## 3. Intent Detection & Guardrails

To manage user interaction reliably and defend against malicious prompts, every incoming query is routed through a security and intent analysis pipeline:

1. **Guardrails Check (`agent/guardrails.py`)**: Intercepts requests looking for prompt injections, competitor tools, recruitment law/legal compliance advice, or general resume/career coaching.
2. **Intent Classification (`agent/classifier.py`)**: Classifies the query into one of:
   - `clarification`: Clarifies vague queries with minimal questions.
   - `recommendation`: Requests shortlists.
   - `comparison`: Compares two tests using catalog facts only.
   - `refinement`: Modifies parameters of active recommendations.
   - `refusal` / `injection attempt`: Safely rejected.

---

## 4. Prompt Engineering & Validation Loop

### Prompt Guidelines
- **Strict Grounding**: The generator is constrained to retrieved catalog items. Prompts explicitly state: *"You may ONLY choose from the retrieved catalog documents. Never create products. Never fabricate URLs."*
- **Formatting**: The system enforces a precise Markdown table output conforming to the sample schema:
  `| # | Name | Test Type | Keys | Duration | Languages | URL |`

### Validation Loop
Before returning responses to the user:
1. Candidate tests are checked against the loaded `catalog.json` database.
2. The URL, name, and test type are verified.
3. Duplicates are removed.
4. If the number of items falls outside the limits (1 to 10), the retriever retries with a broader query (query expansion).
5. If the LLM generates a response containing unverified URLs or names, the system intercepts and enforces compliance by sanitizing the response table.

---

## 5. Architectural Tradeoffs & Decisions

### Decision 1: Baking Models & Data in Docker Image
*Tradeoff*: Increases the size of the Docker image (~600MB) but guarantees that when the container boots on Render, it requires zero external HTTP network requests to Hugging Face or other servers to fetch model weights. This avoids runtime timeouts, latency spikes, and boot-up failures.

### Decision 2: Stateless Conversation State Reconstruction
*Tradeoff*: Sending the entire conversation history increases input token count, but eliminates database/session state overhead. This ensures the API is completely stateless, facilitating horizontal scaling and simpler load balancing.

### Decision 3: Deterministic Hybrid Reranker before LLM Generation
*Tradeoff*: Rather than letting the LLM search and rerank items via long prompts (prone to context window distractions and hallucinations), we perform hybrid search and reranking programmatically in Python, providing the LLM with only the top 10 validated items. This ensures 100% accuracy in links and product names.
