# 3_persona_system_langgraph.md

# Notebook 3 - Implementing a Persona System in LangGraph

## Objective

This notebook introduces the concept of encapsulating each persona into an **Agent** object and orchestrating the conversation using **LangGraph**.

Unlike previous notebooks where LangGraph directly interacted with the LLM, each node now represents an intelligent agent capable of generating structured responses and deciding who should speak next.

---

# Learning Objectives

By the end of this notebook you should understand:

- How to encapsulate an LLM into a reusable Agent class
- How to separate prompts from execution logic
- How LangGraph manages conversation state
- How structured outputs drive graph routing
- How MemorySaver enables persistent conversations
- How thread_id identifies independent conversations
- The difference between graph execution and conversation routing

---

# High-Level Architecture

```text
                User

                  │

          LangGraph State

                  │

      -------------------------
      │          │          │
 Teacher     Student     Parent
      │          │          │
      └──────────┼──────────┘
                 │
          Structured JSON
                 │
          Route Next Speaker
                 │
            Update State
                 │
            Continue Graph
```

Unlike previous notebooks:

Notebook 2

```text
Prompt
   ↓
LLM
   ↓
Structured Output
```

Notebook 3

```text
Prompt
   ↓
Agent
   ↓
LLM
   ↓
Structured Output
   ↓
LangGraph Routing
   ↓
Next Agent
```

---

# Personas

Each persona is defined using three components:

```python
role
backstory
directive
```

Example

```python
teacher_args = {
    "role": "Teacher",
    "backstory": "...",
    "directive": "..."
}
```

This keeps prompts organized and reusable.

---

# Shared Prompt Template

Instead of writing three prompts

- Teacher
- Student
- Parent

A single template is used with placeholders.

Conceptually:

```text
SYSTEM

You are {role}

Backstory:
{backstory}

Directive:
{directive}

Conversation:
{messages}
```

Each Agent simply injects its own values.

Benefits:

- One prompt
- Multiple personas
- Easy maintenance

---

# Structured Output

The notebook reuses the structured output concepts introduced previously.

Instead of returning text only

```text
Sure, let's discuss...
```

The LLM returns

```json
{
  "speaker": "Teacher",
  "response": [
      "Let's review your assignment."
  ],
  "route": "Student"
}
```

Notice that the output contains:

- Speaker
- Response
- Next speaker

The **route** field controls LangGraph execution.

---

# Response Schema

Pydantic validates every response.

```python
class AgentResponse(BaseModel):

    speaker
    response
    route
```

Benefits

- Prevents malformed outputs
- Guarantees required fields exist
- Removes manual JSON parsing

---

# Shared Arguments

Instead of repeating

- prompt
- llm
- schema
- parser

for every agent,

the notebook creates

```python
shared_args
```

which are merged into every persona.

Benefits

- Less duplicated code
- Easier maintenance
- Easier configuration changes

---

# The Agent Class

This is the most important concept in the notebook.

Instead of LangGraph directly calling the LLM

```text
Graph
   ↓
LLM
```

the graph calls

```text
Graph
   ↓
Agent
   ↓
Prompt
   ↓
LLM
   ↓
Parser
   ↓
Python Object
```

The Agent becomes an abstraction layer.

Responsibilities:

- Build prompts
- Call the LLM
- Parse JSON
- Validate output
- Return structured responses

---

# Message Conversion

The Agent contains helper methods

```python
_convert_to_local()

_convert_to_global()
```

Purpose:

LangGraph and the LLM represent conversations differently.

The Agent converts between both formats.

Think of it as an adapter.

---

# LangGraph State

The graph stores the shared conversation.

Typical state

```python
State

messages

speakers
```

Every node reads

```text
messages
```

and appends new responses.

The graph owns the conversation.

Not the individual agents.

---

# Routing

Each response determines who speaks next.

Example

```json
{
    "route": "Student"
}
```

LangGraph uses this value to decide which node executes next.

Conceptually

```text
Teacher

↓

Student

↓

Parent

↓

Teacher

↓

End
```

---

# MemorySaver

```python
checkpointer = MemorySaver()
```

MemorySaver stores graph checkpoints after every node.

It saves:

- Messages
- Variables
- Graph position

This enables conversation persistence.

---

# thread_id

Every conversation receives a unique identifier.

Example

```python
config = {
    "configurable": {
        "thread_id": str(uuid.uuid4())
    }
}
```

Benefits

Conversation A

```text
thread_id = 123
```

Conversation B

```text
thread_id = 456
```

Same graph

Different memories

---

# Recursion Limit

```python
config = {
    "recursion_limit": 1000
}
```

Important:

This **does NOT** mean the graph will execute 1000 turns.

It only prevents infinite loops.

The conversation stops whenever

```python
route == "End"
```

or

the graph reaches END.

---

# Local Execution Changes

The NVIDIA notebooks use

```python
stream_from_app()
```

which communicates with

```text
lg_viz:3002
```

This visualization service only exists inside the NVIDIA environment.

Running locally produces

```text
HTTPConnectionPool(host='lg_viz')
```

The solution is to stream directly from LangGraph.

```python
for event in app.stream(
    initial_inputs,
    config=config,
    stream_mode="updates",
):
    print(event)
```

---

# Local Environment Fixes

Because we are running locally with Ollama

```python
llm = ChatOpenAI(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)
```

we discovered an issue.

Do NOT place

```python
agent_dict
```

inside the LangGraph state.

Reason

The state is checkpointed.

The Agent contains

- LLM client
- HTTP client
- Thread locks (RLock)

These cannot be serialized.

This causes

```text
TypeError:
cannot pickle '_thread.RLock'
```

Correct approach

Only store data inside the graph state.

Good

```python
messages

speakers

turn_count
```

Bad

```python
LLM

Agent

Database connection

Tool client

HTTP client

agent_dict
```

Keep Agent configurations outside the graph and access them from the node.

---

# Conversation Flow

```text
Initial State

↓

Teacher

↓

Student

↓

Teacher

↓

Parent

↓

Teacher

↓

End
```

Each step

1. Reads graph state
2. Builds prompt
3. Calls LLM
4. Parses JSON
5. Chooses next speaker
6. Updates graph state
7. Continues or ends

---

# Differences vs CrewAI

CrewAI

```text
Agent

↓

Task

↓

Crew

↓

Done
```

LangGraph

```text
Agent

↓

Graph Node

↓

State Update

↓

Routing

↓

Conditional Edge

↓

Loop

↓

Checkpoint

↓

Resume
```

CrewAI hides orchestration.

LangGraph exposes orchestration.

---

# Key Takeaways

✅ Personas are encapsulated inside reusable Agent objects.

✅ Prompts are shared using templates instead of duplication.

✅ Structured outputs are used for routing, not only validation.

✅ LangGraph state should only contain serializable data.

✅ MemorySaver checkpoints the graph after every node.

✅ thread_id separates multiple conversations using the same graph.

✅ recursion_limit only protects against infinite loops.

✅ Local execution should use `app.stream()` instead of NVIDIA's `stream_from_app()`.

✅ Agent configuration objects should remain outside the graph state to avoid serialization errors.

---

# Enterprise Design Pattern

```text
                 LangGraph

                     │

          Shared Conversation State

                     │

     ┌───────────────┼───────────────┐

     │               │               │

 Teacher Agent   Student Agent   Parent Agent

     │               │               │

     └───────────────┼───────────────┘

            Structured Responses

                     │

              Route Next Speaker

                     │

              Continue Graph
```

This pattern scales naturally to enterprise AI systems where specialized agents collaborate while LangGraph manages the workflow.