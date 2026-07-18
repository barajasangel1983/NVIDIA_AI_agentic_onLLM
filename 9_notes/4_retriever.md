# Notebook 4 - Retriever & Deep Research Agent

## Objective

This notebook extends the basic LangGraph conversational agent by introducing a **Retrieval-Augmented Generation (RAG)** workflow capable of:

- Planning multiple research queries
- Searching both local knowledge and the Internet
- Reranking retrieved information
- Building a high-quality context before generating an answer

This notebook represents the transition from a simple chatbot into a true **Agentic RAG** architecture.

---

# High-Level Architecture

```text
                User
                  │
                  ▼
           Query Planner
                  │
                  ▼
      ┌─────────────────────┐
      │ Semantic Queries    │
      │ Web Queries         │
      │ Big Questions       │
      └─────────────────────┘
                  │
      ┌───────────┴────────────┐
      ▼                        ▼
Local Semantic Search      Internet Search
      │                        │
      └───────────┬────────────┘
                  ▼
        Combined Retrievals
                  │
                  ▼
         Global Reranking
                  │
                  ▼
        Filtered Context
                  │
                  ▼
               LLM
                  │
                  ▼
            Final Answer
```

---

# Major Concepts Learned

## 1. Retrieval-Augmented Generation (RAG)

Instead of relying only on the LLM's internal knowledge, the agent retrieves relevant external information before answering.

Benefits:

- More accurate answers
- Reduced hallucinations
- Ability to answer questions about proprietary documents
- Easily updated knowledge base

---

## 2. Local Semantic Retrieval

The notebook implements semantic search using a local CrossEncoder.

Pipeline:

```text
User Query
      │
      ▼
Create Query-Document Pairs
      │
      ▼
CrossEncoder
      │
      ▼
Relevance Scores
      │
      ▼
Sort Results
      │
      ▼
Top K Documents
```

Local implementation:

```python
CrossEncoder(
    "BAAI/bge-reranker-base"
)
```

instead of NVIDIA's cloud reranker.

---

## 3. Reranking

Embedding similarity retrieves candidate documents quickly.

The reranker improves quality by comparing:

```text
Question

+

Document

↓

Relevance Score
```

Unlike embeddings, a CrossEncoder evaluates both texts simultaneously.

Benefits:

- Better context
- Better answers
- Lower hallucination rate

---

## 4. Retrieval Node

The retrieval node becomes part of the LangGraph workflow.

Input:

```text
Graph State
```

Output:

```text
Updated Graph State
```

It extracts the latest user question, performs retrieval, and stores the retrieved documents inside the graph state.

---

## 5. Why Context Uses a Set

Instead of

```python
context = []
```

the notebook uses

```python
context = set()
```

Reason:

Multiple searches may retrieve identical documents.

A set automatically removes duplicates.

Example:

```text
Query A

↓

Doc1
Doc2

Query B

↓

Doc2
Doc3
```

Result:

```text
Doc1

Doc2

Doc3
```

instead of duplicated documents.

---

## 6. Query Planning

One of the most important additions.

Instead of searching exactly what the user asked, the LLM first plans the research.

Example:

User:

```text
Tell me about AI agents.
```

Planner generates:

Big Questions

- What is an AI Agent?
- How have AI agents evolved?

Semantic Queries

- Agent Architecture
- Multi-Agent Systems
- LangGraph Agents

Web Queries

- Latest AI Agent Research
- AI Agent Trends

This dramatically improves retrieval quality.

---

## 7. Structured Output with Pydantic

The planner returns a Python object instead of free text.

```python
class Queries(BaseModel):

    big_questions

    semantic_queries

    web_search_queries
```

Advantages:

- No JSON parsing
- Type safety
- Automatic validation
- Easy maintenance

---

## 8. JSON Schema Generation

Pydantic automatically converts the model into a JSON Schema.

```python
Queries.model_json_schema()
```

LangChain injects this schema into the system prompt.

The LLM now knows exactly which structure to return.

Single source of truth:

Python Model

↓

JSON Schema

↓

Prompt

↓

Validation

↓

Python Object

---

## 9. Deep Research

The notebook introduces a planning stage before retrieval.

Instead of

```text
User

↓

Retriever
```

the flow becomes

```text
User

↓

Planner

↓

Multiple Queries

↓

Retriever
```

This is a defining characteristic of Agentic AI.

---

## 10. Multi-Source Retrieval

Information comes from two sources.

Local knowledge:

- Vector retrieval
- CrossEncoder reranking

Internet:

- DuckDuckGo Search (DDGS)

Results are merged into a single retrieval pool.

---

## 11. Global Reranking

After collecting many chunks from multiple searches, the notebook performs another reranking step.

Pipeline:

```text
36 Retrieved Chunks

↓

CrossEncoder

↓

Top 5 Chunks
```

This produces a much cleaner context for the LLM.

---

# Local Modifications

The NVIDIA notebook uses:

- ChatNVIDIA
- NVIDIA Reranker
- stream_from_app()
- course_utils
- NVIDIA web services

Local replacement:

LLM

```python
ChatOpenAI(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)
```

Semantic Reranker

```python
CrossEncoder(
    "BAAI/bge-reranker-base"
)
```

Web Search

```python
DDGS()
```

Conversation Loop

```python
app.stream(...)
```

instead of

```python
stream_from_app(...)
```

---

# Graph Built in This Notebook

```text
START
   │
   ▼
User
   │
   ▼
Query Planner
   │
   ▼
Retrieval Router
   │
   ▼
Semantic Retrieval
   │
   ▼
Web Retrieval
   │
   ▼
Global Reranking
   │
   ▼
Agent
   │
   ▼
START
```

---

# Production Improvements Identified

This notebook produces a very capable prototype.

For production, improvements include:

### Persistence

Replace

```python
MemorySaver()
```

with

- PostgreSQL
- Redis
- SQLite
- Managed checkpoint storage

---

### Vector Database

Instead of searching all documents:

```text
Documents

↓

Embeddings

↓

Vector DB

↓

Top 20

↓

CrossEncoder

↓

Top 5
```

---

### Metadata

Each retrieved chunk should include:

- document ID
- title
- revision
- page
- source
- permissions

---

### Citations

Return:

```text
Answer

Sources
```

instead of only the answer.

---

### Retrieval Threshold

Ignore documents with very low reranking scores.

Prevent irrelevant context from reaching the LLM.

---

### Intent Router

Not every user message requires retrieval.

Possible routes:

- Direct answer
- Local retrieval
- Web search
- Both
- Tool execution

---

### Security

Treat retrieved documents as untrusted input.

Prevent prompt injection from retrieved content.

---

### Access Control

Retrieve only documents the authenticated user is allowed to access.

---

### API Layer

Replace notebook interaction with:

FastAPI

or

Django

---

### Observability

Log:

- latency
- retrieval scores
- generated queries
- selected sources
- prompt tokens
- completion tokens

---

### Evaluation

Create a benchmark measuring:

- Recall@K
- Hallucination rate
- Citation accuracy
- Latency
- Answer quality

---

# Key Takeaways

- Agentic RAG is much more than vector search.
- Query planning significantly improves retrieval quality.
- Pydantic schemas provide structured, validated LLM outputs.
- CrossEncoders produce far better rankings than embedding similarity alone.
- Combining semantic search and web search creates a richer research workflow.
- LangGraph allows retrieval, planning, reranking, and generation to be modeled as independent graph nodes.
- A production RAG system requires persistence, security, metadata, observability, evaluation, and scalable retrieval infrastructure in addition to the AI models.

---

# Final Architecture

```text
                  User
                    │
                    ▼
             LangGraph Agent
                    │
        ┌───────────┴────────────┐
        ▼                        ▼
 Query Planning            Conversation State
        │
        ▼
Semantic Queries
Web Queries
Big Questions
        │
        ▼
Semantic Search (Vector DB)
        │
        ▼
Web Search (DDGS)
        │
        ▼
Merged Retrievals
        │
        ▼
CrossEncoder Global Reranking
        │
        ▼
Top Context
        │
        ▼
Local LLM (Qwen via Ollama)
        │
        ▼
Final Answer + Sources
```

## Overall Learning Outcome

This notebook demonstrates how to evolve from a **basic conversational agent** into an **Agentic Retrieval-Augmented Generation (Agentic RAG) system**. The key innovation is separating the workflow into specialized graph nodes—planning, retrieval, reranking, and generation—allowing the agent to reason about *how* to answer before producing a response. This modular architecture is the foundation for scalable, enterprise-grade AI assistants.