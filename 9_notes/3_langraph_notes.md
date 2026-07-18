# Notebook 3 - LangGraph Fundamentals

## Overview

This notebook introduced **LangGraph**, a framework for building stateful, multi-step AI workflows. Unlike traditional LangChain chains that execute once from input to output, LangGraph models applications as graphs where nodes execute functions, update shared state, and dynamically determine what happens next.

The biggest conceptual shift is that the **LLM becomes only one component of a larger workflow**, while LangGraph manages memory, execution flow, routing, and persistence.

---

# Key Concepts

## State

The **State** is the shared memory of the graph.

Every node:

- Receives the current state
- Reads information from it
- Updates part of it
- Returns only the changes

Example:

```python
class State(TypedDict):
    messages: Annotated[list, add_messages]
    interactions: Annotated[int, operator.__add__]
    extra_kwargs: Optional[dict]
```

Unlike normal variables, the state persists throughout the entire execution of the graph.

---

## Nodes

A node is simply a Python function.

Example:

```python
def user(state):
    ...

def agent(state):
    ...

def route(state):
    ...
```

Each node performs one task.

Examples:

- Collect user input
- Call an LLM
- Query a database
- Execute a tool
- Make a routing decision

---

## Edges

Edges connect nodes together.

```python
builder.add_edge(START, "user")
builder.add_edge("user", "agent")
builder.add_edge("agent", "route")
```

Graph:

```
START
   ↓
User
   ↓
Agent
   ↓
Route
```

Unlike LangChain, execution is controlled explicitly through graph edges.

---

## START and END

Every LangGraph starts at:

```
START
```

and eventually reaches:

```
END
```

These are predefined LangGraph nodes.

---

# Dynamic Routing

Unlike fixed edges, nodes can dynamically determine where execution continues.

Example:

```python
return Command(
    update={"interactions": 1},
    goto="user"
)
```

or

```python
return {"interactions": 1}
```

which implicitly ends the graph.

This allows:

- Loops
- Conditional execution
- Branching logic
- Human approval flows

---

# Interrupts

One of LangGraph's most powerful features.

Instead of:

```python
input()
```

the graph uses

```python
interrupt("[User]:")
```

Execution pauses.

The graph state is checkpointed.

Later the graph resumes exactly where it stopped.

Flow:

```
Node
   ↓
interrupt()
   ↓
Graph pauses
   ↓
User responds
   ↓
Command(resume=...)
   ↓
Graph continues
```

This enables long-running workflows that may wait minutes, hours, or days.

---

# Command

Command objects allow a node to:

- Update state
- Choose the next node

Example:

```python
Command(
    update={...},
    goto="agent"
)
```

Without Command, execution follows the predefined graph edges.

---

# Reducers (Annotated)

LangGraph uses reducers to merge state updates.

## add_messages

```python
messages: Annotated[list, add_messages]
```

Instead of replacing messages:

```
Old messages
↓

New message
```

LangGraph automatically appends them:

```
Old messages
+
New message
=
Conversation history
```

---

## operator.__add__

```python
interactions: Annotated[int, operator.__add__]
```

Instead of replacing the counter:

```
3

↓

1
```

LangGraph performs:

```
3 + 1 = 4
```

Very useful for:

- Counters
- Scores
- Statistics

---

# Conversation Memory

Unlike earlier notebooks, the LLM receives the entire conversation.

Instead of

```python
llm.invoke(question)
```

the graph executes

```python
llm.invoke(state["messages"])
```

Meaning the model receives:

```
User

↓

Assistant

↓

User

↓

Assistant

↓

Current User Message
```

allowing contextual conversations.

---

# Checkpoint Memory

```python
MemorySaver()
```

stores graph checkpoints.

This enables:

- Resume after interrupts
- Persistent conversation state
- State inspection
- State history

Memory is isolated by

```python
thread_id
```

Each conversation has its own memory.

---

# Thread ID

```python
config = {
    "configurable": {
        "thread_id": uuid.uuid4()
    }
}
```

The thread_id identifies a conversation.

Different thread IDs create completely independent memories.

---

# Reading Memory

Current state:

```python
snapshot = app.get_state(config)

snapshot.values
```

Conversation history:

```python
snapshot.values["messages"]
```

Interaction counter:

```python
snapshot.values["interactions"]
```

History of all checkpoints:

```python
list(app.get_state_history(config))
```

---

# Streaming

Instead of waiting for the final answer:

```
Input

↓

LLM

↓

Output
```

LangGraph streams events.

Stream modes include:

- messages
- values
- updates
- debug

This enables ChatGPT-style token streaming.

---

# Graph Execution

Execution flow:

```
START
   │
   ▼
User Node
(interrupt)
   │
   ▼
Wait for User
   │
   ▼
Resume
   │
   ▼
Agent Node
(LLM)
   │
   ▼
Route Node
   │
   ├── stop → END
   │
   └── continue → User
```

This creates an infinite conversation loop until the routing node decides to terminate.

---

# What Changed Compared to LangChain?

LangChain:

```
Input

↓

Prompt

↓

LLM

↓

Answer
```

LangGraph:

```
Shared State

↓

Node

↓

State Update

↓

Routing

↓

Node

↓

State Update

↓

...
```

LangGraph manages:

- State
- Routing
- Memory
- Interrupts
- Checkpoints
- Execution Flow

instead of only prompt execution.

---

# Engineering Takeaways

The notebook demonstrates several important software engineering concepts:

- Strongly typed graph state using TypedDict.
- Reducers for automatic state merging.
- Graph-based execution instead of nested function calls.
- Separation between workflow logic and business logic.
- Streaming architecture for interactive applications.
- Checkpointing for resumable execution.

---

# Adapting the Notebook for Local Ollama

Replace all NVIDIA-specific models with:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2,
)
```

No other major changes are required.

---

# How This Fits into OpenClaw

This notebook provides the architectural foundation for OpenClaw.

Instead of a simple chatbot:

```
Discord

↓

LLM

↓

Response
```

OpenClaw will evolve into a LangGraph workflow:

```
Discord / API

↓

Receive Message

↓

Intent Detection

↓

Router

├── RAG

├── Calculator

├── Email

├── Calendar

├── Manufacturing Tools

└── General Chat

↓

Validation

↓

Memory

↓

Response

↓

END
```

Every box becomes a reusable LangGraph node.

---

# Suggested `src/` Architecture

```
src/

graph/
│
├── state.py
├── builder.py
├── nodes.py
├── router.py
├── memory.py
├── reducers.py
├── streaming.py
└── interrupts.py
```

Instead of redefining everything inside notebooks, future projects should import reusable graph components from `src/graph`.

---

# Key Takeaways

- LangGraph is a workflow engine, not just an LLM wrapper.
- State is the central source of truth shared by every node.
- Nodes perform individual tasks and return only state updates.
- Reducers control how state changes are merged.
- Interrupts allow workflows to pause and resume later.
- MemorySaver checkpoints the graph state for persistence.
- Thread IDs isolate independent conversations.
- Commands enable dynamic routing between nodes.
- Streaming allows real-time token generation.
- LangGraph is significantly better suited than simple LangChain chains for enterprise AI systems.
- This notebook establishes the architecture that will scale into multi-agent systems, RAG platforms, and enterprise copilots like OpenClaw.