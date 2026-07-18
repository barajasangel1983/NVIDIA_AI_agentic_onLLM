
2t_tools.ipynb
File
this is teh 2t tools notebooks lets check it up

Worked for 12s
You are not missing a pip package called ddgs_cache.

The notebook imports:

from ddg_cache import cached_ddg_search, quick_search, search_and_summarize
Notice the name is:

ddg_cache
not:

ddgs_cache
More importantly, ddg_cache appears to be a custom course module, located here in the NVIDIA training environment:

sys.path.append("/dli/task/composer/microservices")
That means the original course container probably contains a file such as:

/dli/task/composer/microservices/ddg_cache.py
It is not part of the normal ddgs installation and does not appear to be a public PyPI dependency. The public package you installed is correctly imported as:

from ddgs import DDGS
The official DDGS project only provides the search client; the caching, database initialization, fallback logic, and summarization functions in this notebook are course-specific wrappers. 

Your options locally
Option 1: Use DDGS directly
Replace or comment out:

from ddg_cache import cached_ddg_search, quick_search, search_and_summarize

from ddg_cache import init_database
await init_database()
Then modify the tool:

@tool
async def search_internet(
    user_question: str | List[str],
    context: Optional[List[str]] = None,
    final_query: Optional[str] = None,
):
    """Search the internet using DDGS."""

    if not final_query:
        final_query = (
            user_question
            if isinstance(user_question, str)
            else " ".join(user_question)
        )

    return DDGS().text(
        final_query,
        max_results=5
    )
This is the easiest solution for completing the notebook locally.

Option 2: Copy the course file
While running the original NVIDIA DLI environment, locate it with:

find /dli/task -name "ddg_cache.py"
Then copy ddg_cache.py and any related dependencies into your local project, for example:

3_src/
└── tools/
    └── ddg_cache.py
You would then import it with:

from tools.ddg_cache import (
    cached_ddg_search,
    quick_search,
    search_and_summarize,
    init_database,
)
This may require additional course-specific services, databases, models, or containers, so copying only the file may not be sufficient.

What ddg_cache adds
The custom module likely provides these extra layers:

DDGS search
    ↓
Cache previous searches
    ↓
Retry or fallback logic
    ↓
Store results in a database
    ↓
Summarize retrieved pages
    ↓
Return a cleaner answer to the agent
For now, use Option 1 and call DDGS().text() directly. The cached version is an enhancement, not essential to understanding tool calling.


d5ede270-ce9b-456c-ad26-1ce5703fb91c.png
what is this doing ?

6208dda1-75c5-423f-9f27-cd62d52b1980.png
what can we do wit this one 

The error is happening because your environment does not have the legacy LangChain package installed:

ModuleNotFoundError: No module named 'langchain_classic'
This notebook is demonstrating the older ReAct agent + AgentExecutor pattern. In LangChain v1, that legacy functionality was moved into a separate package named langchain-classic. 

Fastest fix: install the missing package
Run this in a notebook cell:

%pip install -U langchain-classic
Then restart the notebook kernel and test:

import langchain_classic.agents as lc_agents

print("langchain_classic imported successfully")
The pip package uses a hyphen:

langchain-classic
but the Python import uses an underscore:

langchain_classic
What this cell is trying to demonstrate
The code creates a classic ReAct agent:

agent = lc_agents.create_react_agent(
    lc_agent_llm,
    [search_knowledge],
    prompt,
    ...
)
ReAct means approximately:

Reason
   ↓
Choose an action/tool
   ↓
Execute the tool
   ↓
Observe the result
   ↓
Reason again
   ↓
Final answer
Then:

agent_executor = lc_agents.AgentExecutor(
    agent=agent,
    tools=toolbank,
    verbose=True,
    ...
)
provides the execution loop.

The distinction is:

agent
decides what action to take.

AgentExecutor
actually manages the loop, executes tools, collects observations, and returns the final answer.

There is another issue in the code
The agent is created with only one tool:

[search_knowledge]
but the executor receives:

tools=toolbank
Your toolbank contains several tools:

[
    search_internet,
    search_knowledge,
    calculate,
    execute_python,
    random_choice
]
That mismatch may cause problems because the prompt tells the agent about one set of tools while the executor has another set.

Use the same tool list in both places:

agent = lc_agents.create_react_agent(
    lc_agent_llm,
    toolbank,
    prompt,
    stop_sequence=True,
)

agent_executor = lc_agents.AgentExecutor(
    agent=agent,
    tools=toolbank,
    verbose=True,
    handle_parsing_errors=True,
)
Or, if this particular exercise should use only the knowledge-search tool:

react_tools = [search_knowledge]

agent = lc_agents.create_react_agent(
    lc_agent_llm,
    react_tools,
    prompt,
    stop_sequence=True,
)

agent_executor = lc_agents.AgentExecutor(
    agent=agent,
    tools=react_tools,
    verbose=True,
    handle_parsing_errors=True,
)
Suggested corrected version for the course exercise
import langchain_classic.agents as lc_agents
from IPython.display import display
from langchain_nvidia_ai_endpoints import ChatNVIDIA

base_llm = ChatNVIDIA(
    model="meta/llama-3.1-8b-instruct",
    base_url="http://llm_client:9000/v1",
    max_tokens=1000,
)

lc_agent_llm = base_llm

react_tools = [search_knowledge]

agent = lc_agents.create_react_agent(
    llm=lc_agent_llm,
    tools=react_tools,
    prompt=prompt,
    stop_sequence=True,
)

agent_executor = lc_agents.AgentExecutor(
    agent=agent,
    tools=react_tools,
    verbose=True,
    handle_parsing_errors=True,
)

try:
    result = await agent_executor.ainvoke(
        {
            "input": "What is my first name?",
            "chat_history": (
                "Customer: Hi! My name is Bob\n"
                "Agent: Hello Bob! Nice to meet you."
            ),
        }
    )

    print("\nFinal output:")
    print(result["output"])

except Exception as e:
    print("Exception:", e)
Why chat_history is a string here
This older ReAct prompt expects text like:

Customer: Hi! My name is Bob
Agent: Hello Bob! Nice to meet you.
It does not necessarily expect modern LangChain message objects such as:

HumanMessage(...)
AIMessage(...)
The model should infer from the history that the user's first name is:

Bob
Therefore, it should answer directly without using search_knowledge.

Better long-term option
The official LangChain documentation now describes this classic create_react_agent implementation as older and recommends the newer:

from langchain.agents import create_agent
for production-style implementations. 

A modern equivalent is approximately:

from langchain.agents import create_agent

agent = create_agent(
    model=base_llm,
    tools=[search_knowledge],
    system_prompt="You are a helpful NVIDIA chatbot.",
)

result = await agent.ainvoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Hi! My name is Bob",
            },
            {
                "role": "assistant",
                "content": "Hello Bob! Nice to meet you.",
            },
            {
                "role": "user",
                "content": "What is my first name?",
            },
        ]
    }
)
For this notebook, I would first install langchain-classic and preserve the original exercise. Later, when we refactor reusable code into 3_src, we should use the modern create_agent() architecture rather than carrying the legacy AgentExecutor pattern forward.


for your suggested version, remember im not using teh Nvidia envieronment and im running all this local , us e instead

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2,
)

Memory updated
Understood. For your local notebooks, replace the NVIDIA model configuration with your Ollama-compatible ChatOpenAI client.

Use this version:

import langchain_classic.agents as lc_agents

from langchain_openai import ChatOpenAI
from IPython.display import display


# Local Ollama model exposed through the OpenAI-compatible API
llm = ChatOpenAI(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2,
)

lc_agent_llm = llm


# Use the same tools when constructing and executing the agent
react_tools = [search_knowledge]


# Construct the classic ReAct agent
agent = lc_agents.create_react_agent(
    llm=lc_agent_llm,
    tools=react_tools,
    prompt=prompt,
    stop_sequence=True,
)


# AgentExecutor manages the ReAct loop:
# reasoning -> tool call -> observation -> final answer
agent_executor = lc_agents.AgentExecutor(
    agent=agent,
    tools=react_tools,
    verbose=True,
    handle_parsing_errors=True,
)


try:
    result = await agent_executor.ainvoke(
        {
            "input": "What is my first name?",
            "chat_history": (
                "Customer: Hi! My name is Bob\n"
                "Agent: Hello Bob! Nice to meet you."
            ),
        }
    )

    print("\nFinal Output:")
    print(result["output"])

except Exception as e:
    print("Exception:", e)
Before running it, make sure Ollama is active and the model is available:

ollama list
You should see:

qwen3:8b
You can also validate the OpenAI-compatible endpoint with:

response = llm.invoke("Reply with only: Ollama is working")
print(response.content)
One possible issue with Qwen3
Qwen3 models may produce reasoning content or formatting that does not perfectly follow the older ReAct parser expected by:

create_react_agent()
The classic parser expects output similar to:

Thought: I should inspect the conversation history.
Final Answer: Your first name is Bob.
Or, when using a tool:

Thought: I need to search the knowledge base.
Action: search_knowledge
Action Input: {"query": "NVIDIA DIGITS"}
If Qwen returns additional tags such as:

<think>
...
</think>
the classic agent parser may fail. You already have:

handle_parsing_errors=True
which helps, but it may not solve every case.

For this specific question:

What is my first name?
the correct behavior is to read the supplied chat_history and answer:

Bob
It should not call search_knowledge.

Also, throughout these notebooks, we should replace code like:

from langchain_nvidia import NVIDIA
or:

from langchain_nvidia_ai_endpoints import ChatNVIDIA
with your local configuration:

from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2,
)

7e8a09ba-e1a5-4c71-a034-270624f745c4.png
what do we change in all these?

You have two different agent architectures mixed together:

AgentExecutor from langchain_classic

A LangGraph-based agent expected by later cells

That is why this fails:

langgraph_agent_executor.get_state(config).values
Your current object is an AgentExecutor, and AgentExecutor does not have:

.get_state()
get_state() belongs to a compiled LangGraph graph. 

The cleanest solution is to replace the classic ReAct agent with the modern LangChain create_agent(), which creates a LangGraph graph underneath. Then the later notebook cells using get_state() and conversational threads will work. 

Replace the agent creation cell
Use this local Ollama version:

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver


llm = ChatOpenAI(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2,
)


# Temporary in-memory conversation storage
checkpointer = InMemorySaver()


langgraph_agent_executor = create_agent(
    model=llm,
    tools=toolbank,
    system_prompt=(
        "You are a helpful AI assistant. "
        "Use the available tools when needed. "
        "Answer directly when the answer is already available "
        "from the conversation history."
    ),
    checkpointer=checkpointer,
)
A checkpointer is required when you want the agent to retain thread-level conversation state and later retrieve it with get_state(). 

Define the thread configuration
Add this cell before invoking the agent:

config = {
    "configurable": {
        "thread_id": "tools-notebook-session-1"
    }
}
The thread_id identifies the conversation. Every call that uses the same thread ID shares the saved message history. 

Replace the first invocation
Instead of the classic format:

{
    "input": "...",
    "chat_history": "..."
}
the LangGraph agent uses a messages state.

Use:

result = await langgraph_agent_executor.ainvoke(
    {
        "messages": [
            (
                "human",
                "Hi! My name is Bob."
            ),
            (
                "assistant",
                "Hello Bob! Nice to meet you."
            ),
            (
                "human",
                "What is my first name?"
            ),
        ]
    },
    config=config,
)

print(result["messages"][-1].content)
Expected output:

Your first name is Bob.
No tool should be needed because the answer already exists in the message history.

Fix the get_state() cell
This original cell can now work:

state = langgraph_agent_executor.get_state(config)

state.values
To print only the messages:

for message in state.values["messages"]:
    print(f"{message.type}: {message.content}")
Or inspect the most recent response:

state.values["messages"][-1].content
The important distinction is:

state
is a state snapshot object, while:

state.values
contains the actual state dictionary.

Fix the cell that only contains the variable name
This cell:

langgraph_agent_executor
was failing because the variable had never been created.

After running the new creation cell, it should display an object representing a compiled graph.

You can also inspect its type:

type(langgraph_agent_executor)
It should be a compiled LangGraph graph rather than a classic AgentExecutor.

Fix the follow-up question
Your current cell appears to use something like:

messages = await langgraph_agent_executor.ainvoke(
    {
        "messages": (
            "human",
            "Can you now see..."
        )
    }
)
There are two issues:

A single message should be inside a list.

You must provide the same config to continue the same conversation.

Use:

result = await langgraph_agent_executor.ainvoke(
    {
        "messages": [
            (
                "human",
                "Can you now tell me my first name again?"
            )
        ]
    },
    config=config,
)

print(result["messages"][-1].content)
Because the same thread ID is used, the agent should remember that the name is Bob.

Complete corrected sequence
You can replace the affected section with this complete version:

from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver


# 1. Local Ollama model
llm = ChatOpenAI(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2,
)


# 2. Memory/checkpoint storage
checkpointer = InMemorySaver()


# 3. Build the LangGraph-based agent
langgraph_agent_executor = create_agent(
    model=llm,
    tools=toolbank,
    system_prompt=(
        "You are a helpful AI assistant. "
        "Use tools only when needed. "
        "Use the conversation history when it already contains the answer."
    ),
    checkpointer=checkpointer,
)


# 4. Conversation/thread identifier
config = {
    "configurable": {
        "thread_id": "tools-notebook-session-1"
    }
}


# 5. First conversation
result = await langgraph_agent_executor.ainvoke(
    {
        "messages": [
            ("human", "Hi! My name is Bob."),
            ("assistant", "Hello Bob! Nice to meet you."),
            ("human", "What is my first name?"),
        ]
    },
    config=config,
)

print("First response:")
print(result["messages"][-1].content)


# 6. Inspect saved state
state = langgraph_agent_executor.get_state(config)

print("\nSaved messages:")
for message in state.values["messages"]:
    print(f"{message.type}: {message.content}")


# 7. Ask a follow-up using the same thread
follow_up = await langgraph_agent_executor.ainvoke(
    {
        "messages": [
            ("human", "Can you tell me my first name one more time?")
        ]
    },
    config=config,
)

print("\nFollow-up response:")
print(follow_up["messages"][-1].content)
What changed conceptually
The older implementation used:

AgentExecutor
+ input
+ chat_history string
The replacement uses:

LangGraph agent
+ messages state
+ checkpointer
+ thread_id
That gives you:

invoke agent
    ↓
save state
    ↓
get_state(config)
    ↓
invoke again with same thread_id
    ↓
conversation continues
This aligns the code with the later notebook cells and is also the architecture we should preserve when moving reusable agent code into 3_src.


ok im sone with teh niotebook,, give me a .md for notes

# 2t - Tools

## Overview

This notebook introduces one of the most important concepts in Agentic AI: **Tool Calling**.

Until this point, the LLM could only generate text. In this notebook we extend its capabilities by allowing it to **call Python functions**, retrieve external information, perform calculations, execute code, and interact with external systems.

This is the first step from a **chatbot** to an **AI Agent**.

---

# Learning Objectives

- Understand what a Tool is
- Convert Python functions into AI tools
- Learn how LangChain exposes tool metadata to an LLM
- Understand Tool Calling and Tool Selection
- Learn ReAct Agent architecture
- Compare Classic Agents vs LangGraph Agents
- Understand how conversation state is managed
- Prepare for multi-agent workflows

---

# From Chatbot to Agent

Previous notebooks:

```
User
   │
   ▼
Prompt
   │
   ▼
LLM
   │
   ▼
Answer
```

After adding tools:

```
               User
                 │
                 ▼
              AI Agent
                 │
      ┌──────────┴──────────┐
      ▼                     ▼
    LLM               Python Tools
      │                     │
      └──────────┬──────────┘
                 ▼
           Final Response
```

The LLM can now decide **when to use external capabilities**.

---

# What is a Tool?

A Tool is simply a Python function exposed to the LLM.

Example:

```python
@tool
def calculate(expression: str):
    ...
```

The decorator automatically provides:

- Tool name
- Description
- Input schema
- Return type

The LLM never sees the Python implementation.

Instead it sees something conceptually like:

```
Tool:
calculate

Description:
Perform mathematical calculations.

Arguments:
expression: string
```

---

# Tool Binding

```python
tool_arg_generator = llm.bind_tools(toolbank)
```

This is one of the most important lines in the notebook.

It changes the model behavior from:

```
Question
    │
    ▼
LLM
    │
    ▼
Text
```

to

```
Question
    │
    ▼
LLM
    │
    ▼
Tool Call
```

The LLM now knows:

- Available tools
- Tool descriptions
- Tool arguments
- JSON schema

---

# Tool Selection

When asking:

```
What's the new LangGraph middleware abstraction?
```

The LLM does **NOT** answer immediately.

Instead it generates:

```json
{
    "name":"search_internet",
    "args":{
        ...
    }
}
```

Notice:

- No tool has executed yet.
- The LLM is only planning.

This stage is called **Tool Selection**.

---

# Tool Calling Pipeline

A modern AI Agent follows three stages:

```
            User Question
                  │
                  ▼
        LLM decides what to do
                  │
                  ▼
        Generate Tool Call
                  │
                  ▼
          Execute Tool
                  │
                  ▼
          Tool Result
                  │
                  ▼
        LLM generates answer
```

The notebook demonstrates the **planning phase** before the actual tool execution.

---

# Structured Tool Arguments

The LLM does not produce free-form text.

Instead it generates structured JSON.

Example:

```json
{
    "expression":"12*8"
}
```

or

```json
{
    "user_question":"LangGraph middleware",
    "context":[...]
}
```

This allows Python to directly execute the correct function.

---

# Pydantic Schemas

Tool inputs are described using Pydantic.

Example:

```python
class SearchInput(BaseModel):
    query: str
```

Benefits:

- Input validation
- JSON schema generation
- Better prompting
- Safer execution

This is exactly the same pattern used in:

- FastAPI
- MCP Servers
- REST APIs
- Enterprise services

---

# SCHEMA_HINT

The notebook introduces:

```python
SCHEMA_HINT
```

Purpose:

Automatically inject the JSON schema into the prompt so the LLM knows the expected output format.

Instead of guessing the format, the model receives explicit instructions.

---

# Tool Execution vs Tool Planning

Very important distinction:

Planning:

```
LLM

↓

search_internet(
    query="LangGraph middleware"
)
```

Execution:

```
Python

↓

search_internet()

↓

Internet

↓

Results
```

Only after execution does the LLM produce the final answer.

---

# ReAct Agent

The notebook introduces the classic ReAct Agent.

ReAct means:

```
Reason

↓

Act

↓

Observe

↓

Reason

↓

Final Answer
```

Instead of immediately answering, the model repeatedly thinks, acts, observes, and continues reasoning.

---

# AgentExecutor

Classic LangChain separates:

```
Agent
```

from

```
AgentExecutor
```

Responsibilities:

Agent:

- Decide next action

AgentExecutor:

- Execute tools
- Collect observations
- Continue the loop
- Return final answer

---

# Classic Agents vs Modern Agents

Older notebooks use:

```
create_react_agent()

↓

AgentExecutor
```

Modern LangChain uses:

```python
create_agent()
```

which internally builds a LangGraph graph.

Modern architecture:

```
User

↓

LangGraph

↓

State

↓

Tools

↓

LLM

↓

Answer
```

This architecture is more flexible and scalable.

---

# Conversation State

Classic ReAct:

```
chat_history

↓

String
```

Modern LangGraph:

```
messages

↓

Structured State
```

Example:

```python
[
    ("human","Hi"),
    ("assistant","Hello"),
    ("human","What's my name?")
]
```

State becomes a first-class object instead of plain text.

---

# Thread Memory

Modern agents introduce:

```python
thread_id
```

Example:

```python
config = {
    "configurable":{
        "thread_id":"session-1"
    }
}
```

Benefits:

- Persistent conversations
- Multi-session support
- Long-running agents
- Human-in-the-loop workflows

---

# Checkpointer

LangGraph stores state using a Checkpointer.

Example:

```python
InMemorySaver()
```

Responsibilities:

- Save conversation
- Resume execution
- Recover state
- Enable follow-up questions

---

# get_state()

LangGraph agents expose:

```python
agent.get_state(config)
```

Useful for:

- Debugging
- Inspecting conversation history
- Viewing internal state
- Agent visualization

Classic AgentExecutor does **not** support this.

---

# Human-in-the-Loop

LangGraph supports interruptions.

Workflow:

```
Agent

↓

Needs approval

↓

Pause

↓

Human input

↓

Resume

↓

Continue execution
```

This is extremely important for enterprise workflows involving:

- SAP transactions
- Purchase Orders
- Work Orders
- Emails
- ERP updates

---

# Utility Functions (course_utils.py)

The notebook also introduced several reusable helper functions.

### chat_with_chain()

Creates a terminal-based chatbot.

Responsibilities:

- Maintain conversation history
- Stream responses
- Handle Ctrl+C interruptions

---

### batch_process()

Runs multiple tasks concurrently.

Useful for:

- Metadata generation
- Embeddings
- Classification
- Document processing

---

### get_schema_hint()

Automatically generates JSON formatting instructions from a Pydantic schema.

---

### stream_from_app()

Streams LangGraph execution while simultaneously:

- Printing messages
- Showing state updates
- Sending debug information
- Supporting interruptions

---

# Local Development Notes

The NVIDIA course uses:

```python
ChatNVIDIA(...)
```

For local development using Ollama:

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="qwen3:8b",
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    temperature=0.2,
)
```

This provides an OpenAI-compatible interface while running everything locally.

---

# Enterprise AI Connection

Replace the demo tools:

```
calculate()

search_internet()

random_choice()
```

with enterprise tools:

```
SAP Inventory

MES Production

Power BI

Snowflake

PLC

Document Search

RAG

ERP

Maintenance System
```

Example:

```
User

↓

"How many pallets of Pedigree are available?"

↓

LLM

↓

sap_inventory_lookup()

↓

SAP

↓

Inventory

↓

LLM

↓

Final Answer
```

This is the foundation of enterprise AI platforms.

---

# Refactoring Opportunity (3_src)

This notebook introduces the first reusable components for the project.

Suggested structure:

```
3_src/

├── tools/
│   ├── calculator.py
│   ├── search.py
│   ├── sap_tools.py
│   ├── mes_tools.py
│   └── rag_tools.py
│
├── schemas/
│   ├── calculator_schema.py
│   ├── search_schema.py
│   └── inventory_schema.py
│
├── agents/
│   ├── base_agent.py
│   └── manufacturing_agent.py
│
└── prompts/
    └── system_prompts.py
```

By moving tools into reusable modules, later notebooks can focus on orchestration rather than redefining the same functionality.

---

# Key Takeaways

- Tools transform an LLM into an AI Agent.
- A Tool is simply a Python function with metadata.
- The LLM first **plans**, then **calls**, then **answers**.
- Tool Calling relies on structured JSON arguments.
- Pydantic provides robust input schemas.
- ReAct agents follow a Reason → Act → Observe loop.
- Modern LangChain is built on **LangGraph**, not the legacy AgentExecutor.
- Conversation history is now stored as structured **State**.
- Thread IDs and Checkpointers enable persistent conversations.
- These same patterns extend directly to enterprise AI systems by replacing demo tools with SAP, MES, ERP, SQL, RAG, and other business integrations.

---

# Personal Notes

**Big idea of this notebook:**

> An LLM becomes an Agent when it can decide **which tool to use**, **how to call it**, **execute the tool**, and **reason over the result**. Tool calling is the bridge between language models and real-world software systems, making it the foundation for enterprise Agentic AI.

