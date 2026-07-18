# Notebook 2 - Structuring

## NVIDIA Agentic AI - Notebook 2: Structuring

---

# Overview

This notebook introduces one of the most important concepts in Agentic AI:

> **An LLM should not be treated as a deterministic computer. Its primary role is to transform unstructured human language into structured information that software can reliably consume.**

The notebook demonstrates this principle using the classic **"How many R's are in Strawberry?"** problem and explores several techniques to improve the reliability of LLM-based applications.

Topics covered:

- Why conversational AI is insufficient for production systems
- Reasoning vs. computation
- Chain-of-Thought prompting
- Code generation for deterministic tasks
- Canonical representations
- Structured outputs
- JSON schemas using Pydantic
- Enterprise design patterns for Agentic AI

---

# Learning Objectives

After completing this notebook, you should understand:

- Why LLMs should not perform deterministic computations.
- The difference between reasoning and computation.
- When Chain-of-Thought improves responses.
- Why deterministic software is still necessary.
- What canonical representations are.
- How structured outputs improve reliability.
- How Pydantic schemas validate model responses.
- Why structured outputs are the foundation of production AI systems.

---

# 1. Going Beyond Turn-Based Chatbots

The previous notebook implemented a traditional chatbot.

```
User
   │
Prompt
   │
LLM
   │
Natural Language Response
```

Although conversationally powerful, this architecture has several limitations:

- Responses are unpredictable.
- Formatting changes between requests.
- Outputs are difficult to parse.
- Hallucinations may occur.
- Software integrations become fragile.

For enterprise applications, we need outputs that are predictable and machine-readable.

---

# Three Types of AI Agents

## 1. Thinking Agent

The model reasons before responding.

Examples:

- Chain-of-Thought
- Reflection
- Multi-step reasoning
- Reasoning models

Best suited for:

- Planning
- Problem decomposition
- Decision making

---

## 2. Computing Agent

Instead of reasoning, the model generates executable code.

The code performs deterministic calculations and returns the result.

Best suited for:

- Mathematics
- Counting
- Data processing
- Validation

---

## 3. Structuring Agent

Instead of producing free-form text, the model returns structured data.

Example:

```json
{
  "intent": "book_flight",
  "destination": "Paris",
  "date": "Tomorrow"
}
```

This structured representation is much easier for applications to consume.

---

# Pattern to Remember

> **Thinking improves answers.**
>
> **Computing guarantees answers.**
>
> **Structuring guarantees interfaces.**

---

# 2. The Strawberry Problem

The notebook revisits the famous question:

> **How many R's are in Strawberry?**

Many language models answer incorrectly.

Why?

Because LLMs do **not** literally count characters.

Instead, they predict the most probable next token based on training data.

They understand language remarkably well, but they are not symbolic computers.

---

# Key Lesson

LLMs perform:

```
Semantic Approximation
```

They do **not** perform:

```
Exact Computation
```

---

# Pattern to Remember

Whenever a task involves:

- Counting
- Sorting
- Arithmetic
- Validation
- Parsing
- String manipulation

Ask yourself:

> **Should the LLM actually perform this task?**

Often the answer is:

**No. Let software perform deterministic operations.**

---

# 3. Three Possible Solutions

## Option 1 — Accept the Limitation

Allow the model to answer naturally.

Suitable for:

- Chatbots
- Brainstorming
- Creative writing

Not recommended for production systems.

---

## Option 2 — Improve Reasoning

Use prompts such as:

```
Think step by step.
```

or

```
Explain your reasoning.
```

This is known as **Chain-of-Thought prompting**.

Reasoning often improves answer quality because the model generates additional intermediate reasoning before producing the final answer.

---

## Important Observation

Reasoning is **not** computation.

The model is still predicting language.

It simply has more opportunities to arrive at a better answer.

---

# Pattern to Remember

```
Reasoning ≠ Computation
```

---

# Reasoning Models

Modern reasoning models are trained to naturally produce intermediate reasoning steps.

Advantages:

- Better planning
- Better decomposition
- Higher accuracy

However:

- They can still hallucinate.
- They are still language models.
- They cannot replace deterministic algorithms.

---

# Pattern to Remember

> Reasoning models are **better language models**, not symbolic AI systems.

---

## Option 3 — Force Computation

Instead of asking:

```
How many R's are in Strawberry?
```

Generate code:

```python
word.count("r")
```

Execute the code.

Return the result.

Advantages:

- Deterministic
- Repeatable
- Testable
- Correct

---

# Pattern to Remember

Use LLMs for:

- Understanding language
- Translating intent
- Planning

Use software for:

- Computation
- Validation
- Execution

---

# 4. Leaky Abstractions

Natural language is inherently ambiguous.

Users might ask:

```
Book me a flight.

Reserve airfare.

I need to fly tomorrow.

Can you get me a ticket?
```

All of these requests represent the same business action.

---

# Canonical Representation

Convert multiple natural language expressions into one standardized representation.

Example:

User input:

```
I'd like a flight to Paris tomorrow morning.
```

Canonical form:

```json
{
  "intent": "book_flight",
  "destination": "Paris",
  "date": "Tomorrow",
  "time": "Morning"
}
```

Applications consume the structured object instead of raw language.

---

# Why Canonical Forms Matter

Without canonical representations:

Every downstream application must understand natural language.

With canonical representations:

Every downstream system only processes structured data.

---

# Pattern to Remember

```
Natural Language
        ↓
Canonical Representation
        ↓
Business Logic
        ↓
API
        ↓
Database
```

The LLM should exist primarily at the translation layer.

---

# 5. Structured Outputs

Instead of returning free-form text:

```
Tell me about this customer.
```

Return a predefined schema.

Example:

```python
class Customer(BaseModel):
    name: str
    email: str
    age: int
    vip_status: bool
```

The model fills each field.

---

Benefits:

- Predictable
- Machine-readable
- Easier to validate
- Easier to automate

---

# 6. Pydantic Schemas

The notebook uses **Pydantic** to define output structures.

Example:

```python
class Person(BaseModel):
    name: str
    age: int
    occupation: str
```

Benefits:

- Type validation
- Required fields
- Automatic JSON schema generation
- Serialization
- Error detection

---

# Pattern to Remember

```
Schema
      ↓
Validation
      ↓
Reliable Object
      ↓
Application Logic
```

---

# 7. LangChain Structured Output

LangChain allows schemas to be attached directly to the LLM.

Example:

```python
structured_llm = llm.with_structured_output(
    schema=AgentThought.model_json_schema(),
    strict=True
)
```

Instead of returning plain text, the model returns a validated object.

Workflow:

```
User
   │
Prompt
   │
LLM
   │
JSON Schema
   │
Validated Object
   │
Application
```

---

# 8. Structured Thought Objects

One example used in the notebook is:

```text
user_intent

reason_for_rejecting

reasons_for_responding

should_you_respond

final_response
```

Instead of only generating an answer, the model also exposes:

- User intent
- Decision rationale
- Whether the request should be answered
- Final response

Applications can inspect these fields before acting.

---

# 9. Prompt Injection Considerations

The notebook explains that structured output is not a perfect solution.

Potential issues include:

- Server-side prompt injection
- Client-side prompt injection
- Conflicting schema instructions
- Models not trained for structured outputs

These factors may reduce output quality.

---

# Pattern to Remember

Structured output guarantees:

**Format**

It does **not** guarantee:

**Truth**

Validation ensures the structure is correct—not necessarily the content.

---

# 10. Structured Output vs. Chain-of-Thought

## Chain-of-Thought

Advantages:

- Better reasoning
- Better explanations
- Improved planning

Disadvantages:

- Verbose
- Difficult to parse
- Not deterministic

---

## Structured Output

Advantages:

- Consistent format
- Machine-readable
- Easy API integration
- Validation support

Disadvantages:

- Requires schema design
- Depends on model quality

---

# Major Enterprise Pattern

Most production AI systems follow this architecture:

```
Conversation
        ↓
Intent Extraction
        ↓
Structured Output
        ↓
Business Logic
        ↓
Tool Calls
        ↓
Response
```

---

# Enterprise Design Patterns to Remember

## Pattern 1 — LLM as Translator

```
Natural Language
        ↓
Structured Data
```

The LLM translates human language into structured information.

---

## Pattern 2 — LLM + Deterministic Software

```
Understand
      ↓
Plan
      ↓
Compute
      ↓
Respond
```

Separate semantic understanding from deterministic execution.

---

## Pattern 3 — Validation Layer

```
LLM
 ↓
JSON Schema
 ↓
Validation
 ↓
Application
```

Never trust raw LLM output.

Always validate it.

---

## Pattern 4 — Intent First

```
User Request
      ↓
Intent Extraction
      ↓
Decision
      ↓
Action
      ↓
Response
```

Many agent frameworks first determine user intent before selecting tools or generating responses.

---

## Pattern 5 — Canonical Representation

```
Many User Inputs
        ↓
One Canonical Object
        ↓
Business Logic
```

Canonical forms reduce ambiguity and simplify downstream integrations.

---

# Key Takeaways

- LLMs are semantic engines, not deterministic computers.
- Chain-of-Thought improves reasoning but does not guarantee correctness.
- Deterministic computations should be delegated to software.
- Structured outputs provide reliable interfaces between LLMs and applications.
- Pydantic schemas enforce predictable, validated responses.
- Canonical representations simplify enterprise integrations.
- Validation guarantees structure—not factual correctness.
- Modern Agentic AI systems rely heavily on structured outputs as the interface between human language and traditional software.

---

# Personal Summary

The most important lesson from this notebook is that **LLMs should not be responsible for everything**.

Instead:

- Let the LLM understand human language.
- Convert that understanding into a structured representation.
- Validate the structure using schemas.
- Delegate deterministic work to software and tools.
- Return a final response based on verified results.

This architecture is the foundation of most modern production AI systems, including RAG pipelines, tool-calling agents, multi-agent systems, and enterprise AI platforms.