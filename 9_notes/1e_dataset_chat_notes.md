# Notebook 1e – Dataset Chat (Part 2)

## Objective
Teach how to provide external knowledge to an LLM by converting a dataset into prompt context.

## Pipeline

CSV
→ Pandas DataFrame
→ JSON Records
→ Human-readable text (stringify)
→ Context String
→ LLM Prompt

## Key Concepts

- LLMs cannot directly read CSVs, databases, or files.
- Applications must transform structured data into natural language.
- Each dataset entry is converted into a readable paragraph using `stringify()`.
- All entries are concatenated into a single context string (`raw_context`).
- The context string is included in the prompt sent to the LLM.

## Token Counting

- Characters are not the same as tokens.
- LLMs are limited by token count, not character count.
- Dataset used:
  - ~50,559 characters
  - ~10,107 tokens

## Histogram

The histogram shows the token length of each workshop entry, illustrating that document sizes vary and consume different amounts of the context window.

## Limitation

Sending the entire dataset works only for small collections.

As datasets grow, prompt size exceeds the model's context window.

## Connection to RAG

This notebook implements a naive "manual RAG" approach:

Entire Dataset
→ Prompt
→ LLM

Future notebooks replace this with:

Dataset
→ Embeddings
→ Vector Database
→ Similarity Search
→ Top-k Relevant Documents
→ LLM

## Main Takeaway

The LLM only knows what is included in the prompt. RAG exists to retrieve and inject only the most relevant context while staying within the model's token limits.

# Notebook 1e – Dataset Chat

## Objective

Learn how to augment an LLM with external knowledge by transforming a structured dataset into prompt context. This notebook introduces the fundamental concepts behind Retrieval-Augmented Generation (RAG) before using embeddings or vector databases.

---

# Part 1 – Basic Chat

This section reuses the concepts from Notebook 1.

## Topics

- Initialize ChatNVIDIA
- Create a prompt template
- Build a LangChain chat chain
- Maintain conversation state
- Send prompts to the LLM

### Takeaway

The LLM only answers based on the prompt and conversation history provided by the application.

---

# Part 2 – Pulling In Some Context

The notebook introduces a dataset containing NVIDIA GTC 2025 workshop information.

## Data Pipeline

CSV
→ Pandas DataFrame
→ JSON Records
→ Human-readable text
→ Context String
→ LLM Prompt

### Loading the Dataset

The CSV file is loaded into a Pandas DataFrame and converted into a list of JSON records for easier processing.

```python
df = pd.read_csv(filepath)
raw_entries = json.loads(df.to_json(orient="records"))
```

### Converting Structured Data into Text

Each workshop entry is converted into a natural language paragraph using the `stringify()` function.

Example:

Before:

```json
{
  "name": "Building AI Agents",
  "instructors": "John Doe",
  "description": "Learn how to build AI agents..."
}
```

After:

```
Building AI Agents

Presenters:
John Doe

Description:
Learn how to build AI agents...
```

LLMs understand natural language much better than raw JSON.

### Building the Context

Every workshop description is concatenated into one large context string.

```
Workshop 1

...

Workshop 2

...

Workshop 3
...
```

This entire context is inserted into the prompt.

### What the LLM Receives

```
SYSTEM:
You are an AI assistant.

CONTEXT:
<All workshop descriptions>

USER:
Recommend workshops related to robotics.
```

The LLM never reads the CSV directly. It only sees the text included in the prompt.

---

# Token Counting

The notebook introduces prompt size analysis.

Example:

- Characters: ~50,559
- Tokens: ~10,107

LLMs are limited by **tokens**, not characters.

The histogram illustrates the token length of every workshop entry, showing that document sizes vary significantly.

---

# Limitation

Sending the entire dataset works only for small collections.

As datasets grow, prompt size quickly exceeds the model's context window.

This limitation motivates Retrieval-Augmented Generation (RAG).

---

# Part 3 – Summarizing Long Context

Instead of using the original workshop descriptions, the notebook compresses each entry into a shorter summary.

## Summarization Pipeline

Original Workshop
→ LLM Summarization
→ Short Summary
→ New Context

Each workshop is summarized independently.

Example prompt:

```
Context:
<One workshop description>

User:
Summarize the presentation description down to only a few important sentences.
Start with "(Summary)"
```

The output is a much shorter version while preserving the main ideas.

---

# Batch Processing

Rather than summarizing workshops one by one manually, LangChain's batching capabilities are used.

```
67 Workshop Entries
        ↓
Parallel LLM Calls
        ↓
67 Summaries
```

Using:

```python
max_concurrency = 20
```

allows multiple LLM requests to execute concurrently, significantly reducing processing time.

---

# Why Summarize?

Benefits include:

- Reduces token usage
- Creates more consistent document formats
- Makes prompts more efficient
- Lowers inference cost
- Improves scalability

Summarization is a common preprocessing step in production RAG systems.

---

# Connection to RAG

This notebook implements a simple "manual RAG" approach.

Current workflow:

Dataset
→ Convert to Text
→ Entire Context
→ LLM

Future RAG workflow:

Dataset
→ Chunking
→ Embeddings
→ Vector Database
→ Similarity Search
→ Top-k Relevant Documents
→ LLM

The only difference is **how the context is selected**. The LLM interaction remains the same.

---

# Key Concepts Learned

- LLMs cannot directly access CSV files or databases.
- Applications must convert structured data into natural language.
- Context is manually injected into the prompt.
- Prompt size is measured in tokens.
- Context windows limit how much information can be sent.
- Summarization is an effective technique for reducing token usage.
- LangChain batching enables concurrent LLM processing.
- This notebook establishes the conceptual foundation for Retrieval-Augmented Generation (RAG).

---

# Main Takeaway

An LLM only knows what is included in the prompt.

Applications are responsible for retrieving, formatting, compressing, and injecting relevant information into the prompt.

This notebook introduces the core idea behind RAG: augmenting an LLM with external knowledge by transforming raw data into context that fits within the model's token limits.