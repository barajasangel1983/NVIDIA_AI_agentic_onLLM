# Notebook 2 – Introduction to CrewAI

## Objective

This notebook introduces the **CrewAI** framework and demonstrates how multi-agent systems can be built using high-level abstractions instead of manually implementing the orchestration logic. Compared to the custom implementation from Notebook 1, CrewAI automates agent coordination, prompt generation, task execution, and workflow management.

---

# CrewAI Core Components

## LLM

CrewAI provides its own `LLM` wrapper to communicate with language models. It supports OpenAI-compatible APIs, allowing connections to local inference servers such as **Ollama**, **vLLM**, or the OpenAI API.

Example:

```python
from crewai import LLM

llm = LLM(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2,
)
```

### Important

CrewAI and LangChain use different interfaces:

| Framework | Class | Method |
|-----------|-------|--------|
| LangChain | `ChatOpenAI` | `invoke()` |
| CrewAI | `LLM` | `call()` |

These classes are **not interchangeable**.

---

# Agent

An **Agent** represents a persistent AI persona.

Each agent is defined by:

- **Role** – Who the agent is.
- **Goal** – What the agent wants to accomplish.
- **Backstory** – Context and personality.
- **LLM** – The language model assigned to the agent.
- **Verbose** – Enables execution logs.
- **Memory** – Enables or disables long-term memory.

Example:

```python
teacher_agent = Agent(
    role="Teacher",
    goal="Help students understand algorithms",
    backstory="High school computer science teacher...",
    llm=llm,
)
```

An agent defines **identity**, not the work being performed.

---

# Prompt Generation

CrewAI automatically builds the system prompt using the agent definition.

Instead of manually writing prompts such as:

```text
You are a helpful computer science teacher...
```

CrewAI generates the prompt from:

- Role
- Goal
- Backstory
- Current Task

The generated prompt can be inspected using:

```python
Prompts(agent=teacher_agent).task_execution()
```

This is useful for understanding exactly what the LLM receives before execution.

---

# Task

A **Task** defines the work an agent should perform.

A task typically contains:

- **Description** – What needs to be done.
- **Expected Output** – Desired response format.
- **Assigned Agent** – Which agent executes the task.

Example:

```python
teacher_task = Task(
    description="Help the student understand the lesson.",
    expected_output="Supportive and educational conversation",
    agent=teacher_agent,
)
```

Tasks are reusable and independent of agent identity.

The same teacher agent could execute many different tasks without changing its persona.

---

# Crew

A **Crew** is the orchestrator that combines agents and tasks into a workflow.

Example:

```python
chatbot_crew = Crew(
    agents=[teacher_agent, student_agent],
    tasks=[teacher_task, student_task],
    process=Process.sequential,
)
```

The Crew is responsible for:

- Managing execution order
- Building prompts
- Calling the language model
- Passing outputs between tasks
- Coordinating the conversation

---

# Process Types

## Sequential

Tasks execute one after another.

```text
Task 1
   ↓
Task 2
   ↓
Task 3
```

This notebook uses `Process.sequential`.

---

## Hierarchical

A manager agent coordinates the workflow by deciding:

- Which task executes next
- Which agent should perform it

This approach is useful for more advanced agentic applications.

---

# Running the Crew

Execution begins with:

```python
await chatbot_crew.kickoff_async()
```

CrewAI automatically:

- Generates prompts
- Executes tasks
- Invokes the LLM
- Transfers outputs between agents
- Displays execution logs

No manual orchestration logic is required.

---

# CrewAI Workflow

```text
Language Model (LLM)
        │
        ▼
      Agent
(role, goal, backstory)
        │
        ▼
       Task
(description + expected output)
        │
        ▼
       Crew
(agents + tasks + process)
        │
        ▼
 kickoff_async()
        │
        ▼
 Multi-Agent Execution
```

---

# Comparison with Notebook 1

| Notebook 1 (Custom Framework) | Notebook 2 (CrewAI) |
|-------------------------------|---------------------|
| Custom agent class | `Agent` |
| Manual prompt construction | Automatic prompt generation |
| Manual execution loop | `Crew` |
| Manual execution planning | `Task` |
| Manual workflow logic | `Process` |
| Manual state management | Built into CrewAI |
| Manual execution | `kickoff_async()` |

---

# Key Takeaways

- CrewAI is a high-level framework for building multi-agent AI applications.
- An **Agent** defines the identity, behavior, and personality of an AI assistant.
- A **Task** defines the work to be completed independently of the agent's identity.
- A **Crew** orchestrates multiple agents and tasks into a complete workflow.
- CrewAI automatically handles prompt generation, execution flow, and task coordination.
- `Process.sequential` executes tasks in order, while `Process.hierarchical` introduces a manager agent for dynamic task assignment.
- Compared to the custom implementation in Notebook 1, CrewAI greatly reduces boilerplate code by abstracting the orchestration layer, making multi-agent systems easier to develop and maintain.