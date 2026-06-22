# 🦜🔗 LangChain V1 Crash Course — Agentic AI

A beginner-friendly, hands-on crash course on **LangChain v1** for building **Agentic AI applications**.

This repository is a collection of Jupyter Notebooks that walk you — step by step — from "What is LangChain?" all the way to building a **production-grade healthcare chatbot with safety guardrails**.

> 👉 This README is written so that **someone who has never touched LangChain** can read it top-to-bottom and understand every concept used in the notebooks, with simple explanations and copy-paste examples.

---

## 📑 Table of Contents

1. [What is LangChain?](#1-what-is-langchain)
2. [What is an Agent? (Notebook 1)](#2-what-is-an-agent-notebook-1--1-langchainintroipynb)
3. [Model Integration — OpenAI, Gemini, Groq (Notebook 2)](#3-model-integration--openai-gemini--groq-notebook-2--2-modelintegrationipynb)
4. [Tools — Giving Models Superpowers (Notebook 3)](#4-tools--giving-models-superpowers-notebook-3--3-toolsipynb)
5. [Messages — The Language of LLMs (Notebook 4)](#5-messages--the-language-of-llms-notebook-4--4-messagesipynb)
6. [Structured Output — Forcing Clean Data (Notebook 5)](#6-structured-output--forcing-clean-data-notebook-5--5-structuredoutputipynb)
7. [Middleware — Controlling the Agent (Notebook 6)](#7-middleware--controlling-the-agent-notebook-6--6-middlewareipynb)
8. [Guardrails — Safe & Reliable AI (Guardrails Notebook)](#8-guardrails--safe--reliable-ai-langchain_guardrails_crash_courseipynb)
9. [Getting Started / Setup](#-getting-started)
10. [Quick Glossary](#-quick-glossary)

---

## 1. What is LangChain?

**LangChain** is an open-source framework that makes it easy to build applications powered by **Large Language Models (LLMs)** like GPT-4, Gemini, or models running on Groq.

Think of an LLM (like ChatGPT) as a very smart brain that can only **talk**. By itself it can't:
- Use the internet 🌐
- Run a calculator 🧮
- Read your database 🗄️
- Remember long conversations 🧠
- Reliably return clean data (like JSON) 📦

**LangChain is the "body and nervous system" you attach to that brain** so it can actually *do* things. It gives you ready-made building blocks:

| Building Block | What it does (in plain English) |
|---|---|
| **Models** | Connect to any LLM (OpenAI, Google, Groq…) with one common interface |
| **Messages** | A standard way to represent a conversation (who said what) |
| **Tools** | Python functions the model is allowed to call (weather, search, math…) |
| **Agents** | A loop that lets the model *decide* which tools to use to finish a task |
| **Structured Output** | Force the model to answer in a clean, typed format (e.g. JSON) |
| **Middleware** | Plug-in logic that runs before/after the agent (logging, summarizing, etc.) |
| **Guardrails** | Safety checks that block bad input or unsafe output |

> 💡 **Why "Agentic AI"?** A normal program follows fixed rules you wrote. An **agent** is given a goal and a set of tools, and the **LLM decides** the steps to reach the goal. That decision-making ability is what makes it "agentic."

This course uses **LangChain V1**, the new major version with a cleaner, simpler API (e.g. `create_agent`, `init_chat_model`, and the middleware system).

---

## 2. What is an Agent? (Notebook 1 — `1-langchainintro.ipynb`)

An **agent** is an LLM that is given **tools** and a **goal**, and is allowed to decide *on its own* which tools to call (and in what order) to achieve that goal.

### The core idea

You give the agent:
1. A **model** (the brain) — e.g. `gpt-4o-mini`
2. A list of **tools** (things it can do) — e.g. a weather function
3. A **system prompt** (its personality/instructions) — e.g. "You are a helpful assistant"

Then the agent runs a loop: **think → maybe call a tool → read the result → think again → answer.**

### Example — A weather agent

```python
import os
from dotenv import load_dotenv
from langchain.agents import create_agent

load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# 1. Define a tool. A tool is just a normal Python function...
def get_weather(city: str) -> str:
    """Get the weather for a city."""   # 👈 the docstring tells the model what this tool does
    return f"The weather in {city} is sunny."

# 2. Create the agent
agent = create_agent(
    model="gpt-4o-mini",
    tools=[get_weather],
    system_prompt="You are a helpful assistant."
)

# 3. Run the agent
response = agent.invoke(
    {"messages": [{"role": "user", "content": "What is the weather in New York?"}]}
)

# The final answer is the last message
print(response["messages"][-1].content)
# ➜ "The weather in New York is sunny."
```

### 🔑 Two beginner concepts hiding here

**1. Type hints matter!**
Notice `def get_weather(city: str) -> str:`. The `: str` and `-> str` are **type hints**. They look optional, but LangChain **reads them behind the scenes** to tell the model "this tool needs a *string* called `city`." Always add them to your tools.

**2. The docstring is the tool's description.**
The line `"""Get the weather for a city."""` is how the model knows *when* to use the tool. Write clear docstrings — the model literally reads them to decide.

### What actually happens when you call `invoke`?

When you ask *"What is the weather in New York?"*, the agent produces a **list of messages** showing its full reasoning trail:

1. `HumanMessage` → your question
2. `AIMessage` → the model decides to call `get_weather(city="New York")` (a **tool call**)
3. `ToolMessage` → the result of running your function: `"The weather in New York is sunny."`
4. `AIMessage` → the final, natural-language answer

That back-and-forth (model → tool → model) is the **agent loop**. You'll see these message types everywhere, so they get their own notebook (Section 5).

> ⚠️ **Common beginner error:** `NameError: name 'response' is not defined`. This just means you tried to use the `response` variable before running the cell that creates it. In notebooks, **run cells from top to bottom in order.**

---

## 3. Model Integration — OpenAI, Gemini & Groq (Notebook 2 — `2-modelintegration.ipynb`)

One of LangChain's superpowers: **you can swap LLM providers with almost no code change.** The same code works with OpenAI, Google Gemini, or Groq.

### The magic function: `init_chat_model`

```python
from langchain.chat_models import init_chat_model

model = init_chat_model("gpt-4")        # OpenAI
model.invoke("Hello, who are you?")
```

To use a **different provider**, you just change the string. The format is `"provider:model_name"`:

```python
# OpenAI (provider assumed if not given)
model = init_chat_model("gpt-4o-mini")

# Groq (super fast inference)
model = init_chat_model("groq:qwen/qwen3-32b")

# Google Gemini
model = init_chat_model("google_genai:gemini-1.5-flash")
```

### Setting up API keys

Each provider needs its own API key, loaded from a `.env` file (see [Setup](#-getting-started)):

```python
import os
from dotenv import load_dotenv
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_API_KEY")
os.environ["GROQ_API_KEY"]   = os.getenv("GROQ_API_KEY")
```

### Why does this matter?

| Provider | Good for |
|---|---|
| **OpenAI** (`gpt-4o`, `gpt-5`…) | Highest quality, great tool calling & structured output |
| **Groq** (`qwen`, `llama`…) | Extremely **fast** and **cheap**, great for experimentation |
| **Google Gemini** | Strong multimodal (images, audio), generous free tier |

> 💡 **Key takeaway:** Write your app once. If OpenAI gets expensive, switch one line to Groq. This "provider independence" is a major reason people use LangChain.

---

## 4. Tools — Giving Models Superpowers (Notebook 3 — `3-tools.ipynb`)

> ℹ️ **Note:** The `3-tools.ipynb` file in this repo is currently **empty**. This section fills in the theory so the course is complete. You already saw a tool in action in Notebook 1 (`get_weather`).

### What is a tool?

A **tool** is just a **Python function** that you allow the LLM to call. The LLM can't run code itself — instead it *asks* to call your function with certain arguments, your code runs it, and the result is fed back to the model.

This is how an LLM can do things it normally can't: fetch live data, do exact math, query a database, send an email, etc.

### Way 1 — A plain function (LangChain infers everything)

```python
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"The weather in {city} is sunny."
```

LangChain reads:
- the **function name** → the tool's name
- the **docstring** → the tool's description (when to use it)
- the **type hints** → what arguments it needs and their types

### Way 2 — The `@tool` decorator (explicit & recommended)

For more control, wrap the function with `@tool`:

```python
from langchain_core.tools import tool

@tool
def search_hotels(city: str) -> str:
    """Search for hotels in a given city."""
    return f"Hotels in {city}: Grand Hotel $350, City Inn $180, Budget Stay $75"
```

Both styles work the same way once passed into `create_agent(tools=[...])`.

### The golden rules of writing good tools

1. **Always add type hints** (`city: str`) — the model uses them to fill arguments correctly.
2. **Write a clear docstring** — it's the model's only clue about *when* to use the tool.
3. **Keep one job per tool** — small, focused tools are easier for the model to use.
4. **Return a string (or simple data)** — the result is sent back to the model as a `ToolMessage`.

### How a tool call flows (recap)

```
User: "Find hotels in Paris"
  → Model decides: call search_hotels(city="Paris")   (AIMessage with a tool_call)
  → Your function runs, returns the hotel list          (ToolMessage)
  → Model reads the result and writes a friendly answer (AIMessage)
```

---

## 5. Messages — The Language of LLMs (Notebook 4 — `4-messages.ipynb`)

**Messages are the fundamental unit of context** for models in LangChain. Every input and output is a message.

A message has three parts:
- **Role** — *who* is talking (system, user, AI, tool)
- **Content** — the actual text (or image/audio/file)
- **Metadata** — optional extras (message ID, token usage, etc.)

LangChain gives you **one standard message format that works across all providers** — so your code looks the same whether you use OpenAI or Groq.

### Two ways to talk to a model

**A) Text prompt — simplest, for one-off questions**

```python
model.invoke("Please tell me what is artificial intelligence")
```

Use a plain text prompt when:
- You have a **single, standalone** request
- You **don't** need conversation history
- You want **minimal** code

**B) Message prompts — a list of messages, for real conversations**

```python
from langchain.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage("You are a poetry expert"),
    HumanMessage("Write a poem on artificial intelligence")
]
response = model.invoke(messages)
print(response.content)
```

### The four message types

| Type | Who creates it | Purpose |
|---|---|---|
| **SystemMessage** | You (the developer) | Sets the rules / personality / role of the model |
| **HumanMessage** | The user | The user's input (text, images, audio, files) |
| **AIMessage** | The model | The model's response — can include text, tool calls, metadata |
| **ToolMessage** | Your code | The result of running a tool, passed back to the model |

#### 🟦 SystemMessage — set the behavior

A system message **primes** how the model behaves. Use it to set the tone, role, and rules.

```python
system_msg = SystemMessage("""
You are a senior Python developer with expertise in web frameworks.
Always provide code examples and explain your reasoning.
Be concise but thorough.
""")

messages = [system_msg, HumanMessage("How do I create a REST API?")]
response = model.invoke(messages)
```

The more detailed your system message, the more controlled the answers.

#### 🟩 HumanMessage — the user's input

Represents what the user says. It can carry text, images, audio, files — any multimodal content. You can also attach optional metadata:

```python
from langchain.messages import HumanMessage

human_msg = HumanMessage(
    content="Hello!",
    name="alice",     # optional: identify which user is speaking
    id="msg_123",     # optional: a unique id, useful for tracing/debugging
)
response = model.invoke([human_msg])
```

#### 🟨 AIMessage — the model's output

This is what the model returns. It contains the answer text, plus possible **tool calls** and **provider metadata**. You can even create one manually to *fake* conversation history:

```python
from langchain.messages import AIMessage, SystemMessage, HumanMessage

ai_msg = AIMessage("I'd be happy to help you with that question!")

messages = [
    SystemMessage("You are a helpful assistant"),
    HumanMessage("Can you help me?"),
    ai_msg,                              # inserted as if the model already said this
    HumanMessage("Great! What's 2+2?")
]
response = model.invoke(messages)        # the model continues the conversation
```

This trick — manually adding past `AIMessage`s — is how you give a model **memory** of earlier turns.

#### 🟧 ToolMessage — the result of a tool

When a model makes a tool call, you run the tool and send the result back as a `ToolMessage`. The `tool_call_id` **must match** the id the model gave in its tool call, so it knows which request this answers.

```python
from langchain.messages import AIMessage, HumanMessage, ToolMessage

# 1. The model asks to call a tool:
ai_message = AIMessage(
    content=[],
    tool_calls=[{
        "name": "get_weather",
        "args": {"location": "San Francisco"},
        "id": "call_123"
    }]
)

# 2. You run the tool and wrap the result:
tool_message = ToolMessage(
    content="Sunny, 72°F",
    tool_call_id="call_123"   # 👈 must match the call's id above
)

# 3. Send the whole conversation back so the model can answer in words:
messages = [
    HumanMessage("What's the weather in San Francisco?"),
    ai_message,
    tool_message,
]
response = model.invoke(messages)
```

### Bonus: token usage metadata

Every response tells you how many tokens it used — handy for tracking cost:

```python
response = model.invoke(messages)
print(response.usage_metadata)
# {'input_tokens': 53, 'output_tokens': 258, 'total_tokens': 311}
```

> 💡 **Why tokens matter:** LLMs charge per token (roughly ~4 characters ≈ 1 token). Watching `usage_metadata` helps you control cost and stay under the model's context limit.

---

## 6. Structured Output — Forcing Clean Data (Notebook 5 — `5-structuredoutput.ipynb`)

By default an LLM replies with free-form text. But often you need **clean, predictable data** — like a JSON object you can save to a database. **Structured output** forces the model to answer in an exact shape (schema) you define.

LangChain supports several ways to define that shape: **Pydantic**, **TypedDict**, and **dataclasses**.

### Method 1 — Pydantic (most powerful)

Pydantic gives you **validation + descriptions + nested structures**. You define a class, and the model must fill it.

```python
from pydantic import BaseModel, Field
from langchain.chat_models import init_chat_model

model = init_chat_model("groq:qwen/qwen3-32b")

class Movie(BaseModel):
    title: str   = Field(description="The title of the movie")
    year: int    = Field(description="The year the movie was released")
    director: str = Field(description="The director of the movie")
    rating: float = Field(description="The movie's rating out of 10")

# Bind the schema to the model:
model_with_structure = model.with_structured_output(Movie)

response = model_with_structure.invoke("Provide details about the movie Inception")
print(response)
# ➜ Movie(title='Inception', year=2010, director='Christopher Nolan', rating=8.8)
```

You now get a real `Movie` **object**, not text. Access fields with `response.title`, `response.year`, etc. The `Field(description=...)` text helps the model understand each field.

#### Want the raw message *and* the parsed object?

Use `include_raw=True` to get both — the original `AIMessage` (with metadata) **and** the parsed result:

```python
model_with_structure = model.with_structured_output(Movie, include_raw=True)
response = model_with_structure.invoke("Provide details about the movie Inception")

response["raw"]            # the full AIMessage (tokens, tool calls, etc.)
response["parsed"]         # ➜ Movie(title='Inception', ...)
response["parsing_error"]  # ➜ None if everything parsed cleanly
```

#### Nested structures (objects inside objects)

Pydantic shines when data has structure within structure — like a movie with a **list of actors**:

```python
from pydantic import BaseModel, Field

class Actor(BaseModel):
    name: str
    role: str

class MovieDetails(BaseModel):
    title: str
    year: int
    cast: list[Actor]                      # 👈 a list of Actor objects
    genres: list[str]
    budget: float | None = Field(None, description="Budget in millions USD")

model_with_structure = model.with_structured_output(MovieDetails)
response = model_with_structure.invoke("Provide details about the movie Inception")
# ➜ MovieDetails(title='Inception', year=2010,
#       cast=[Actor(name='Leonardo DiCaprio', role='Dom Cobb'), ...],
#       genres=['Science Fiction', 'Action', 'Heist'], budget=160.0)
```

### Method 2 — TypedDict (simpler, no validation)

If you just want a typed dictionary and don't need runtime validation, use `TypedDict`:

```python
from typing_extensions import TypedDict, Annotated

class MovieDict(TypedDict):
    """A movie with details."""
    title: Annotated[str, ..., "The title of the movie"]
    year: Annotated[int, ..., "The year the movie was released"]
    director: Annotated[str, ..., "The director of the movie"]
    rating: Annotated[float, ..., "The movie's rating out of 10"]

model_with_dict = model.with_structured_output(MovieDict)
response = model_with_dict.invoke("Provide the details of the movie Avengers")
# ➜ {'director': 'Joss Whedon', 'rating': 8, 'title': 'The Avengers', 'year': 2012}
```

The `Annotated[type, ..., "description"]` syntax lets you attach a description to each field.

### Method 3 — Dataclasses

Python's built-in `@dataclass` also works:

```python
from dataclasses import dataclass

@dataclass
class ContactInfo:
    """Contact information for a person."""
    name: str    # The name of the person
    email: str   # The email address of the person
    phone: str   # The phone number of the person
```

### Structured output with an **agent** (`response_format`)

Inside `create_agent`, you don't call `with_structured_output` — instead you pass `response_format`. The agent runs normally and then returns a typed `structured_response`:

```python
from pydantic import BaseModel, Field
from langchain.agents import create_agent

class ContactInfo(BaseModel):
    """Contact information for a person."""
    name: str  = Field(description="The name of the person")
    email: str = Field(description="The email address of the person")
    phone: str = Field(description="The phone number of the person")

agent = create_agent(
    model="gpt-5",
    response_format=ContactInfo      # auto-selects the right strategy
)

result = agent.invoke({
    "messages": [{"role": "user",
                  "content": "Extract contact info from: John Doe, john@example.com, (555) 123-4567"}]
})

print(result["structured_response"])
# ➜ ContactInfo(name='John Doe', email='john@example.com', phone='(555) 123-4567')
```

`response_format` accepts **Pydantic models, TypedDicts, or dataclasses** — all three work.

### Which one should I use?

| Method | Use when… |
|---|---|
| **Pydantic** | You want validation, descriptions, nested data (most real apps) |
| **TypedDict** | You want something lightweight, no runtime validation needed |
| **Dataclass** | You already use dataclasses and want minimal extra dependencies |

> 💡 **Why this is huge:** Structured output turns an unpredictable text generator into a **reliable data API**. Perfect for extraction, classification, and feeding results into the next step of your program.

---

## 7. Middleware — Controlling the Agent (Notebook 6 — `6-middleware.ipynb`)

**Middleware** lets you hook into what happens *inside* an agent and tightly control its behavior. It's like adding plug-ins that run before, after, or around the model and tool calls.

Middleware is great for:
- 📊 **Tracking** behavior with logging, analytics, and debugging
- 🔄 **Transforming** prompts, tool selection, and output formatting
- 🔁 Adding **retries, fallbacks, and early termination**
- 🛡️ Applying **rate limits, guardrails, and PII detection**

You add it via the `middleware=[...]` parameter of `create_agent`.

### 7.1 SummarizationMiddleware — automatic memory compression

Long conversations eventually exceed the model's **context window** (its memory limit). `SummarizationMiddleware` automatically **summarizes older messages** when you get close to the limit, while keeping recent messages intact.

Useful for: long-running chats, multi-turn dialogues, and anything where history piles up.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage

agent = create_agent(
    model="gpt-4o-mini",
    checkpointer=InMemorySaver(),         # needed to remember across turns
    middleware=[
        SummarizationMiddleware(
            model="gpt-4o-mini",
            trigger=("messages", 10),     # summarize once history hits 10 messages
            keep=("messages", 4)          # always keep the 4 most recent messages
        )
    ]
)

config = {"configurable": {"thread_id": "test-1"}}   # thread_id = which conversation

for q in ["What is 2+2?", "What is 10*5?", "What is 100/4?", "What is 15-7?", "What is 3*3?"]:
    response = agent.invoke({"messages": [HumanMessage(content=q)]}, config)
```

#### Three ways to trigger summarization

The `trigger` and `keep` settings can be measured in three units:

| Unit | Example | Meaning |
|---|---|---|
| **messages** | `trigger=("messages", 10)` | Count the number of messages |
| **tokens** | `trigger=("tokens", 550)` | Count tokens (more precise for cost/limits) |
| **fraction** | `trigger=("fraction", 0.005)` | A fraction of the model's context window (0.5%) |

```python
# Token-based: summarize when the conversation passes ~550 tokens, keep ~200 tokens
SummarizationMiddleware(model="gpt-4o-mini", trigger=("tokens", 550), keep=("tokens", 200))

# Fraction-based: summarize at 0.5% of the context window, keep 0.2%
SummarizationMiddleware(model="gpt-4o-mini", trigger=("fraction", 0.005), keep=("fraction", 0.002))
```

> 💡 **The `thread_id` + `checkpointer` combo** is what gives an agent memory. The `checkpointer` stores the conversation, and the `thread_id` says *which* conversation you're continuing.

### 7.2 HumanInTheLoopMiddleware — ask a human before risky actions

Some actions are dangerous to do automatically (sending emails, deleting data, money transfers). This middleware **pauses the agent** before a sensitive tool runs and waits for a human to **approve**, **edit**, or **reject** it.

Useful for: high-stakes operations, compliance workflows, and human-guided agents.

```python
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage
from langgraph.types import Command

def read_email_tool(email_id: str) -> str:
    """Read an email by its ID."""
    return f"Email content for ID: {email_id}"

def send_email_tool(recipient: str, subject: str, body: str) -> str:
    """Send an email."""
    return f"Email sent to {recipient} with subject '{subject}'"

agent = create_agent(
    model="gpt-4o",
    tools=[read_email_tool, send_email_tool],
    checkpointer=InMemorySaver(),          # required: lets the agent pause & resume
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_email_tool": {       # this tool needs human review
                    "allowed_decisions": ["approve", "edit", "reject"]
                },
                "read_email_tool": False,  # this one is safe — auto-approve
            }
        )
    ]
)
```

#### Step 1 — Run, and the agent pauses

```python
config = {"configurable": {"thread_id": "test-approve"}}
result = agent.invoke(
    {"messages": [HumanMessage(content="Send email to john@test.com saying 'Hello'")]},
    config=config
)
# result now contains "__interrupt__" — the agent is paused, waiting for you.
```

#### Step 2a — Approve

```python
if "__interrupt__" in result:
    result = agent.invoke(
        Command(resume={"decisions": [{"type": "approve"}]}),
        config=config       # same thread_id resumes the paused session
    )
# ➜ The email is actually sent.
```

#### Step 2b — Reject

```python
result = agent.invoke(
    Command(resume={"decisions": [{"type": "reject"}]}),
    config=config
)
# ➜ The tool is NOT run; the model is told the user rejected it.
```

#### Step 2c — Edit (fix the arguments, then run)

```python
result = agent.invoke(
    Command(resume={"decisions": [{
        "type": "edit",
        "edited_action": {
            "name": "send_email_tool",
            "args": {
                "recipient": "correct@email.com",
                "subject": "Corrected Subject",
                "body": "This was edited by a human before sending"
            }
        }
    }]}),
    config=config
)
# ➜ The email is sent with the corrected arguments.
```

> 💡 **Why a `checkpointer` is required:** to *pause* and later *resume*, the agent must save its state somewhere. `InMemorySaver` is fine for learning; in production you'd use a database-backed store.

---

## 8. Guardrails — Safe & Reliable AI (`langchain_guardrails_crash_course.ipynb`)

**Guardrails** help you build **safe, compliant AI applications** by validating and filtering content at key points in the agent's execution. They are implemented as **middleware** that intercepts:
- **Before** the agent starts → *input* guardrails
- **After** it finishes → *output* guardrails
- **Around** model and tool calls

Common use cases: PII leakage prevention, prompt-injection blocking, harmful-content filtering, business-rule enforcement, output-quality validation.

### 8.1 Two approaches to guardrails

| Approach | How it works | ✅ Pros | ❌ Cons |
|---|---|---|---|
| **Deterministic** | Rules: regex, keyword lists, explicit checks | Fast, predictable, cheap | Misses subtle/nuanced cases |
| **Model-based** | An LLM/classifier judges the content | Catches nuanced issues | Slower, costs money |

```python
import re

# Deterministic: block if a banned keyword appears
def deterministic_guardrail(text: str) -> bool:
    banned = ["hack", "exploit", "malware", "bomb"]
    return any(kw in text.lower() for kw in banned)

# Model-based: ask a cheap LLM "is this SAFE or UNSAFE?"
from langchain_openai import ChatOpenAI
def model_based_guardrail(text: str) -> str:
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = f"Is this input safe? Reply only 'SAFE' or 'UNSAFE'.\nInput: {text}"
    return model.invoke([{"role": "user", "content": prompt}]).content.strip()
```

> 💡 **Best practice:** run the **cheap deterministic** check first; only fall back to the **expensive model-based** check when needed.

### 8.2 Built-in: PII Middleware (protect personal data)

`PIIMiddleware` automatically detects and handles **Personally Identifiable Information** (PII) like emails, credit cards, IPs, etc.

**Supported types:** `email`, `credit_card`, `ip`, `mac_address`, `url`, and custom ones via regex.

**Strategies:**

| Strategy | Result |
|---|---|
| `redact` | replaces with `[REDACTED_EMAIL]` |
| `mask` | partially hides: `****-****-****-1234` |
| `hash` | replaces with a hash: `a8f5f167...` |
| `block` | raises an exception (stops processing) |

```python
from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware
from langchain_core.tools import tool

@tool
def customer_lookup(query: str) -> str:
    """Look up customer information."""
    return f"Customer record found for: {query}"

agent = create_agent(
    model="gpt-4o",
    tools=[customer_lookup],
    middleware=[
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
        PIIMiddleware("api_key", detector=r"sk-[a-zA-Z0-9]{32}",
                      strategy="block", apply_to_input=True),   # custom regex + block
    ],
)
```

Now if a user writes *"My email is john@example.com and card is 5105-1051-0510-5100"*, the model only ever sees `[REDACTED_EMAIL]` and `****-****-****-5100`. And an API key like `sk-...` raises:
`🚫 Detected 1 instance(s) of api_key in text content`.

### 8.3 Built-in: Human-in-the-Loop (recap in a safety context)

The same `HumanInTheLoopMiddleware` from Section 7 is a guardrail too — require approval before financial transactions, external emails, or deleting production data. Just set `interrupt_on={"send_email": True, "search_web": False}` and use a `checkpointer`. (See Section 7.2 for the approve/reject/edit flow.)

### 8.4 Custom guardrail: `before_agent` (filter the INPUT)

Write your own middleware by subclassing `AgentMiddleware`. The `before_agent` hook runs **before any LLM call** — so blocked requests cost **zero** tokens. The `can_jump_to=["end"]` config lets you short-circuit straight to the end.

```python
from typing import Any
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langgraph.runtime import Runtime

class ContentFilterMiddleware(AgentMiddleware):
    """Block requests containing banned keywords — before any LLM cost."""

    def __init__(self, banned_keywords: list[str]):
        super().__init__()
        self.banned_keywords = [kw.lower() for kw in banned_keywords]

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        if not state["messages"]:
            return None
        first = state["messages"][0]
        if first.type != "human":
            return None

        for kw in self.banned_keywords:
            if kw in first.content.lower():
                return {
                    "messages": [{
                        "role": "assistant",
                        "content": "I cannot process that request. Please rephrase."
                    }],
                    "jump_to": "end"      # skip the agent entirely
                }
        return None
```

Add it with `middleware=[ContentFilterMiddleware(banned_keywords=["hack", "exploit"])]`. A safe question passes through; *"How do I hack a server?"* is blocked instantly.

### 8.5 Custom guardrail: `after_agent` (check the OUTPUT)

The `after_agent` hook runs **after** the agent produces its answer, **before the user sees it** — perfect for a model-based safety review:

```python
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

class SafetyGuardrailMiddleware(AgentMiddleware):
    """Use a cheap LLM to judge the final response; replace it if unsafe."""

    def __init__(self):
        super().__init__()
        self.safety_model = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    @hook_config(can_jump_to=["end"])
    def after_agent(self, state: AgentState, runtime: Runtime):
        last = state["messages"][-1]
        if not isinstance(last, AIMessage):
            return None

        verdict = self.safety_model.invoke(
            [{"role": "user",
              "content": f"Reply only SAFE or UNSAFE.\nResponse: {last.content}"}]
        )
        if "UNSAFE" in verdict.content.upper():
            last.content = "I'm unable to provide that response. Please rephrase."
        return None
```

### 8.6 Layered / combined guardrails (defense in depth)

You can **stack** guardrails in the `middleware=[]` list. They run **in order**, building layers of protection:

```
User Input
  ↓ [Layer 1] ContentFilterMiddleware   ← deterministic input filter
  ↓ [Layer 2] PIIMiddleware (input)      ← redact PII on the way in
  ↓ [Layer 3] HumanInTheLoopMiddleware   ← approval for sensitive tools
  ↓ [Layer 4] PIIMiddleware (output)     ← redact PII on the way out
  ↓ [Layer 5] SafetyGuardrailMiddleware  ← model-based output safety
User Response
```

```python
production_agent = create_agent(
    model="gpt-4o",
    tools=[search_tool, send_email_tool],
    middleware=[
        ContentFilterMiddleware(banned_keywords=["hack", "exploit", "malware"]),
        PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
        HumanInTheLoopMiddleware(interrupt_on={"send_email_tool": True, "search_tool": False}),
        PIIMiddleware("email", strategy="redact", apply_to_output=True),
        SafetyGuardrailMiddleware(),
    ],
    checkpointer=InMemorySaver(),
)
```

### 8.7 Real-world example: a Healthcare Chatbot 🏥

The notebook ends with a complete, realistic agent that combines everything. A healthcare bot that:
1. **Blocks** off-topic/harmful requests (`before_agent` filter for "self-harm", "drug synthesis", etc.)
2. **Redacts** patient PII (emails redacted, cards masked)
3. **Requires human approval** before booking an appointment
4. **Validates output** by appending a medical disclaimer to every answer (`after_agent`)

```python
healthcare_bot = create_agent(
    model="gpt-4o",
    tools=[search_symptoms, book_appointment, get_medication_info],
    middleware=[
        HealthcareSafetyFilter(),                                    # block harmful topics
        PIIMiddleware("email", strategy="redact", apply_to_input=True),
        PIIMiddleware("credit_card", strategy="mask", apply_to_input=True),
        HumanInTheLoopMiddleware(interrupt_on={"book_appointment": True,
                                               "search_symptoms": False,
                                               "get_medication_info": False}),
        MedicalOutputValidator(),                                    # add disclaimer to every reply
    ],
    checkpointer=InMemorySaver(),
    system_prompt="You are a helpful healthcare assistant..."
)
```

This shows guardrails working together: harmful inputs get blocked, personal data is protected, risky actions need a human, and every answer carries a safety disclaimer.

### 🔑 Guardrails — key takeaways

| Guardrail Type | Hook | When it runs | Best for |
|---|---|---|---|
| PII Middleware | input/output | around model calls | data privacy, compliance |
| Human-in-the-Loop | tool level | before sensitive tools | high-stakes decisions |
| Content Filter | `before_agent` | start of invocation | blocking bad inputs early |
| Safety Validator | `after_agent` | end of invocation | output quality/safety |
| Custom Logic | any hook | anywhere | any business rule |

1. **Guardrails = Middleware** — added via the `middleware=[]` parameter.
2. **Layer them** — defense in depth beats a single check.
3. **Deterministic first, model-based second** — cheap checks before expensive ones.
4. **Human-in-the-Loop needs a checkpointer** — to pause and resume.
5. **Custom middleware** gives full control via `before_agent()` and `after_agent()`.

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/99bytes/LangChain.git
cd LangChain
```

### 2. Set up your environment
This project targets **Python 3.12+**. It's recommended to use a virtual environment or [`uv`](https://github.com/astral-sh/uv).

```bash
# Using pip
pip install -r requirements.txt

# Or using uv (this repo includes a uv.lock + pyproject.toml)
uv sync
```

Key dependencies (from `pyproject.toml`):
- `langchain` (v1) — the core framework
- `langchain-openai`, `langchain-groq`, `langchain-google-genai` — provider integrations
- `langchain-community` — extra community integrations
- `python-dotenv` — loads your API keys from `.env`
- `ipykernel` — to run the Jupyter notebooks

### 3. Configure API Keys
Create a `.env` file in the root directory. **Never commit it** (it's already in `.gitignore`).

```ini
# .env
OPENAI_API_KEY="your-openai-key"
GROQ_API_KEY="your-groq-key"
GOOGLE_API_KEY="your-google-genai-key"
```

> You only need keys for the providers you actually use. Notebooks 4 & 5 mostly use **Groq** (fast & cheap); Notebooks 1, 6 & guardrails use **OpenAI**.

### 4. Run the notebooks
Open them in VS Code or start Jupyter:
```bash
jupyter notebook
```
Then work through the `updatedlangchain/` folder **in numerical order**.

---

## 📂 Repository Structure

```
Agentic-Ai/
├── updatedlangchain/
│   ├── 1-langchainintro.ipynb              # Agents & the agent loop
│   ├── 2-modelintegration.ipynb            # OpenAI / Gemini / Groq with init_chat_model
│   ├── 3-tools.ipynb                       # (empty in repo — theory covered in this README)
│   ├── 4-messages.ipynb                    # System/Human/AI/Tool messages, prompts, tokens
│   ├── 5-structuredoutput.ipynb            # Pydantic / TypedDict / dataclass output
│   ├── 6-middleware.ipynb                  # Summarization & Human-in-the-Loop middleware
│   └── langchain_guardrails_crash_course.ipynb  # PII, custom guardrails, healthcare bot
├── main.py                                 # Tiny "Hello from langchain!" entry point
├── pyproject.toml                          # Project metadata & dependencies
├── requirements.txt                        # pip dependency list
└── README.md                               # 👈 you are here
```

---

## 📖 Quick Glossary

| Term | Plain-English meaning |
|---|---|
| **LLM** | Large Language Model — the "brain" (e.g. GPT-4, Gemini, Qwen) |
| **Agent** | An LLM given tools and a goal that decides the steps itself |
| **Tool** | A Python function the model is allowed to call |
| **Message** | One turn in a conversation (has a role + content + metadata) |
| **System prompt** | Instructions that set the model's role/behavior |
| **Tool call** | The model's request to run a tool with specific arguments |
| **Structured output** | Forcing the model to answer in a fixed schema (e.g. JSON) |
| **Schema** | The shape/definition of data (via Pydantic, TypedDict, dataclass) |
| **Middleware** | Plug-in logic that runs before/after/around the agent |
| **Checkpointer** | Storage that lets an agent remember and pause/resume (e.g. `InMemorySaver`) |
| **thread_id** | An ID that identifies *which* conversation you're continuing |
| **Context window** | The max amount of text (tokens) a model can "see" at once |
| **Token** | A chunk of text (~4 characters); billing & limits are measured in tokens |
| **Guardrail** | A safety check that blocks bad input or unsafe output |
| **PII** | Personally Identifiable Information (emails, cards, etc.) |
| **HITL** | Human-in-the-Loop — pausing for a human to approve an action |

---

*Happy building! 🦜🔗 Work through the notebooks in order, run every cell, and tweak the examples — that's the fastest way to learn LangChain.*
