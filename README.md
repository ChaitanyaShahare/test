# Financial Analyst Agent: A Beginner's Guide to Agentic AI

This project is a working **AI agent** that acts like a junior financial analyst at a fictional Indian wealth-management firm, *Meridian Wealth Partners*. It answers questions about client portfolios by looking up a SQLite database, searching the firm's policy PDFs, performing financial calculations, and checking live market news.

This guide is written for **new team members with no prior AI background**. Read it from top to bottom and you will be able to explain how agentic AI works and point to the exact file, class, and function that implements each concept.

> **How to read code references:** `Src/agent.py:46` means *file `Src/agent.py`, line 46*. Every concept below links directly to the code. Comments starting with `# CONCEPT:` in the Python files mark the teaching annotations that match these sections.

---

## Contents

1. [What is Agentic AI?](#1-what-is-agentic-ai)
2. [Project Overview](#2-project-overview)
3. [Setup and Running the Project](#3-setup-and-running-the-project)
4. [Core Concepts](#4-core-concepts)
   - [4.1 Core Operating Loop (perceive → reason → act → observe)](#41-core-operating-loop-perceive--reason--act--observe)
   - [4.2 Tool Use (Function Calling)](#42-tool-use-function-calling)
   - [4.3 Memory Architectures](#43-memory-architectures)
   - [4.4 RAG (Retrieval-Augmented Generation)](#44-rag-retrieval-augmented-generation)
   - [4.5 Planning and the System Prompt](#45-planning-and-the-system-prompt)
   - [4.6 Multi-Agent Architecture](#46-multi-agent-architecture)
   - [4.7 Safety](#47-safety)
   - [4.8 Observability and Control](#48-observability-and-control)
5. [Project Map: Every File, Module, Class, and Function](#5-project-map-every-file-module-class-and-function)
6. [Assumptions and Known Gaps](#6-assumptions-and-known-gaps)
7. [Glossary](#7-glossary)
8. [Learning Path](#8-learning-path)
9. [Exercises](#9-exercises)

---

## 1. What is Agentic AI?

### Plain-language definition

A **Large Language Model (LLM)** is an AI program trained on huge amounts of text. You give it text (a **prompt**) and it predicts a helpful reply.

A plain **chatbot** uses an LLM in one step: *question in → answer out*. It can only rely on patterns learned during training, cannot look up live private data, and does not check its own work.

An **AI agent** wraps the LLM in a loop and gives it **tools** (ordinary code functions it can ask to run, such as querying a database or running a calculator). Instead of guessing in one shot, the agent:

1. **Perceives**: reads your question (and later, results from tools).
2. **Reasons**: decides what it needs to know or compute next.
3. **Acts**: asks the program to run a specific tool with specific inputs.
4. **Observes**: reads the tool's output.
5. **Repeats** steps 2–4 until it has enough facts, then writes the final answer.

**Agentic AI** is this pattern of building AI systems that plan, take actions with tools, and inspect the results to decide what to do next.

### A simple analogy

| | Plain chatbot | AI agent |
|---|---|---|
| **Analogy** | A colleague answering from memory in a hallway | A capable assistant at a desk with a database, a filing cabinet, a calculator, and a newspaper |
| **Question:** *"Is Amit's portfolio within our risk policy?"* | Gives a plausible-sounding guess | Looks up Amit's holdings, calculates exact weights, opens the risk policy PDF, and cites the rule and page number |
| **How you verify it** | You can't—there are no steps to check | You can inspect every tool call, input, and result in the trace |

### Why this matters

LLMs on their own can **hallucinate**—state false facts or numbers with high confidence. Wrapping the LLM in an agent loop lets it **ground** every claim in real database rows, real policy pages, and exact Python math.

---

## 2. Project Overview

### What the financial agent does

Suppose a relationship manager asks:

> *"Client CLT-003 wants to buy more Adani Enterprises. Check his current holding as a percentage of his portfolio, look up our single-stock concentration limit for Aggressive investors, and advise whether this is allowed."*

The agent decides on its own to:

1. Call `portfolio_lookup` → reads `CLT-003`'s holdings and `Aggressive` risk profile from SQLite.
2. Call `calculate_metrics` → computes the exact concentration percentage in Python.
3. Call `policy_retriever_tool` → searches the firm's 5 policy PDFs for the single-stock concentration rule (**RAG**, see §4.4).
4. Write a structured answer citing the exact numbers and policy document/page.

### Components at a glance

| Part | Technology | Where |
|---|---|---|
| **Brain (LLM)** | OpenAI `gpt-5-mini` (`temperature=0.7`) | [`Src/agent.py:86`](Src/agent.py#L86), [`Src/agent.py:321`](Src/agent.py#L321) |
| **Agent loop** | LangChain `create_agent` (built on LangGraph) | [`Src/agent.py:320`](Src/agent.py#L320) |
| **5 Tools** | 4 Python `@tool` functions + Tavily web search | [`Src/agent.py:118-260`](Src/agent.py#L118-L260), [`Src/agent.py:103`](Src/agent.py#L103) |
| **Client & market data** | SQLite `data/meridian_wealth.db` (5 clients, 23 holdings, 10 stocks) | [`Src/db_queries.py`](Src/db_queries.py) |
| **Policy knowledge (RAG)** | 5 PDFs in `policy_documents/`, indexed in FAISS | [`Src/rag_pipeline.py`](Src/rag_pipeline.py) |
| **Web server / API** | FastAPI (`POST /main-chat`, `WS /ws`, `GET /health`, etc.) | [`app.py`](app.py) |
| **Chat web UI** | HTML + CSS + vanilla JavaScript | [`frontend/static/index.html`](frontend/static/index.html) |

### Why it is a good learning example

- **Small and readable**: the core agent lives in one ~430-line file ([`Src/agent.py`](Src/agent.py)).
- **Realistic data mix**: combines structured SQL data, unstructured policy PDFs (RAG), deterministic math, and live web search.
- **No-key offline demos**: includes scripted offline examples ([`examples/offline_agent_loop.py`](examples/offline_agent_loop.py) and [`examples/multi_agent_and_hitl_demo.py`](examples/multi_agent_and_hitl_demo.py)) so you can study the mechanics without spending API credits.

> **Disclaimer:** All clients, holdings, prices, and policies in this repository are fictional training data. Nothing produced by this agent is financial advice.

---

## 3. Setup and Running the Project

### Prerequisites

| Requirement | Why you need it | How to verify |
|---|---|---|
| **Python 3.11 or 3.12** | Runs the backend, tools, and demos | `python --version` (or `py --version`) |
| **OpenAI API key** | Powers `gpt-5-mini` and `text-embedding-3-small` embeddings | [platform.openai.com](https://platform.openai.com) |
| **Tavily API key** | Powers live news search (`tavily_search`) | [tavily.com](https://tavily.com) |
| **Git** | Clone/inspect the repository | `git --version` |

> **No API keys yet?** You can still run both offline teaching demos ([Step 5](#step-5-run-the-offline-teaching-demos-no-keys-needed)) and test the database tools directly. Only the live LLM chat and RAG embedding step require keys.

### Step 1: Open a terminal in the project folder

```powershell
cd "C:\all projects\financial agent"
```

### Step 2: Create and activate a virtual environment

A **virtual environment (`venv`)** keeps this project's Python packages isolated from other projects.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

### Step 3: Install packages

`requirements.txt` contains packages for a wider 9-day training course (including `torch`, `crewai`, and `autogen-agentchat` that this app does not import). To install **only what this app needs** (much faster):

```powershell
pip install "langchain>=1.0" "langchain-core>=1.0" "langchain-openai>=1.0" "langchain-community>=0.3" langchain-text-splitters langchain-tavily faiss-cpu pypdf python-dotenv "pydantic>=2" fastapi "uvicorn[standard]"
```

Or install the full course list with `pip install -r requirements.txt`.

### Step 4: Configure API keys (for live runs)

Create a `.env` file in the project root (`.gitignore` prevents it from being committed):

```text
OPENAI_API_KEY=sk-...your-openai-key...
TAVILY_API_KEY=tvly-...your-tavily-key...
```

Both [`app.py:20-21`](app.py#L20-L21) and [`Src/agent.py:21-22`](Src/agent.py#L21-L22) load `.env` automatically at startup. You can verify your setup anytime with:

```powershell
python DEBUG_ENVIRONMENT.py
```

### Step 5: Run the offline teaching demos (no keys needed)

```powershell
python examples/offline_agent_loop.py
python examples/multi_agent_and_hitl_demo.py
```

- `examples/offline_agent_loop.py` runs the real database tools and real LangGraph agent loop with a scripted fake model (`ScriptedLLM`), demonstrating the operating loop, the step limit, and short-term memory.
- `examples/multi_agent_and_hitl_demo.py` demonstrates two concepts **not implemented in the main app**: multi-agent supervision and a human-in-the-loop approval gate (add `--interactive` to type `y/n` yourself).

### Step 6: Start the web server (requires API keys)

```powershell
python app.py
```

At startup, the app verifies the SQLite database, initializes `ChatOpenAI`, indexes the 5 PDFs in `policy_documents/` into FAISS, and initializes Tavily web search. Look for `✅ Agent initialized successfully` in the console.

| URL | What it serves |
|---|---|
| `http://localhost:8000` | Interactive chat web page |
| `http://localhost:8000/docs` | Swagger UI to test every REST endpoint |
| `http://localhost:8000/health` | JSON status of database, RAG pipeline, and LLM |

### Step 7: Run a question from the CLI (requires API keys)

```powershell
python examples/run_agent.py 3
```

Pass `1`–`4` for the built-in sample questions, or pass your own question in quotes. It prints the full step-by-step trace before the final answer.

### API Endpoints at a Glance

| Method & Path | Uses LLM? | Purpose | Code |
|---|---|---|---|
| `POST /main-chat` | Yes | Main chat endpoint; returns answer, `tools_used`, `reasoning_steps`, `sources` | [`app.py:209`](app.py#L209) |
| `POST /api/query` | Yes | Backward-compatible alias forwarding to `/main-chat` | [`app.py:266`](app.py#L266) |
| `WS /ws` | Yes | WebSocket sending `tool_call`, `tool_result`, and `final_response` | [`app.py:318`](app.py#L318) |
| `GET /health` | No | Component readiness (`database`, `rag_pipeline`, `llm`) | [`app.py:116`](app.py#L116) |
| `GET /agent-info` | No | Agent description, tools, and model metadata | [`app.py:146`](app.py#L146) |
| `GET /api/clients` | No | List all 5 clients in SQLite | [`app.py:281`](app.py#L281) |
| `GET /api/client/{id}` | No | Raw portfolio and holdings for one client | [`app.py:294`](app.py#L294) |
| `GET /api/market/{ticker}` | No | Market data for a ticker, sector, or company | [`app.py:306`](app.py#L306) |

Example PowerShell call:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/main-chat -ContentType "application/json" -Body '{"query": "Summarise the portfolio", "client_id": "CLT-002"}'
```

---

## 4. Core Concepts

Every concept below gives: **definition → where it appears in the code → short example**. Concepts not present in the main app are explicitly marked **Not implemented in this project**.

### 4.1 Core Operating Loop (perceive → reason → act → observe)

**Definition.** The operating loop is the heartbeat of an AI agent. Instead of answering once, the agent runs in a cycle until the LLM decides it has enough evidence:

- **Perceive**: receive the user's question (and, on subsequent turns, tool results).
- **Reason**: the LLM reads the message history and chooses either *call a tool* or *write the final answer*.
- **Act**: Python executes the requested tool(s).
- **Observe**: each tool's string output is appended to the conversation as a `ToolMessage` so the LLM can read it on the next cycle.

This loop is commonly called **ReAct** (*Reasoning + Acting*).

```mermaid
flowchart TD
    U(["User question"]) -->|Perceive| M
    M{"LLM (model node)<br/>Reason: tool or answer?"}
    M -->|"Act: request tool call(s)"| T["Tools node<br/>portfolio_lookup · market_data_search<br/>calculate_metrics · policy_retriever_tool · tavily_search"]
    T -->|"Observe: ToolMessage result"| M
    M -->|"No tool call requested"| A(["Final answer"])
    L[["Safety: stop at MAX_AGENT_STEPS = 25"]] -.-> M
```

ASCII version:

```text
  user question
        │  (perceive)
        ▼
  ┌───────────┐   wants a tool (act)    ┌────────────┐
  │    LLM    │ ──────────────────────► │ tools node │
  │  (reason) │ ◄────────────────────── │ (run code) │
  └───────────┘    result (observe)     └────────────┘
        │  no tool call needed
        ▼
   final answer
```

**Where it is in the code:**

| Stage | Where | Details |
|---|---|---|
| Build the loop | [`Src/agent.py:320-325`](Src/agent.py#L320-L325) | `create_agent(...)` builds a two-node LangGraph (`model` ↔ `tools`). The `while` loop lives inside LangGraph, not in hand-written code. |
| Perceive | [`Src/agent.py:360-369`](Src/agent.py#L360-L369) | `invoke_agent()` wraps `query` as `{"role": "user", "content": query}` and calls `agent.invoke(...)`. |
| Reason | [`Src/agent.py:283-305`](Src/agent.py#L283-L305) | `SYSTEM_PROMPT` + message history guide `llm` (`ChatOpenAI`). |
| Act | [`Src/agent.py:118-260`](Src/agent.py#L118-L260) | Runs the selected tool function(s) and returns strings. |
| Observe & stop | [`Src/agent.py:46`](Src/agent.py#L46), [`Src/agent.py:347`](Src/agent.py#L347) | Stops when the LLM emits no `tool_calls`, or when `recursion_limit=MAX_AGENT_STEPS` (25) is hit. |

**Short example (trace produced by `python examples/offline_agent_loop.py`):**

```text
Step 0 | USER: How is client CLT-001 doing?                         ← Perceive
Step 1 | AGENT -> calls 1 tool(s):                                  ← Reason + Act
    portfolio_lookup({"client_id": "CLT-001"})
Step 2 | TOOL RESULT from portfolio_lookup: {"client_id": ...}      ← Observe
Step 3 | AGENT -> calls 1 tool(s):                                  ← Reason + Act
    calculate_metrics({"expression": "return on 2532500 vs cost 1894000"})
Step 4 | TOOL RESULT from calculate_metrics: ... = +33.71%          ← Observe
Step 5 | FINAL ANSWER (79 chars)                                    ← Loop terminates
```

---

### 4.2 Tool Use (Function Calling)

**Definition.** A **tool** is a normal Python function exposed to the LLM. The LLM **never executes code itself**. Instead, via **function calling**, it outputs a structured JSON request (e.g., *"call `portfolio_lookup` with `client_id='CLT-001'`"*), LangChain runs the Python function, and returns the text result.

**Where it is in the code:** The `@tool` decorator converts each function's name, type hints, and docstring into a schema sent to the LLM ([`Src/agent.py:109-115`](Src/agent.py#L109-L115)).

| Tool | Purpose | Backing module | Code |
|---|---|---|---|
| `portfolio_lookup` | Holdings, weights, returns, risk profile | `Src/db_queries.py` (SQLite) | [`Src/agent.py:118-171`](Src/agent.py#L118-L171) |
| `market_data_search` | Price, YTD return, P/E, 52w range, rating | `Src/db_queries.py` (SQLite) | [`Src/agent.py:175-193`](Src/agent.py#L175-L193) |
| `calculate_metrics` | Deterministic return, weight, comparison math | Pure Python (`re`, arithmetic) | [`Src/agent.py:197-232`](Src/agent.py#L197-L232) |
| `policy_retriever_tool` | Semantic search over policy PDFs + citations | `Src/rag_pipeline.py` (FAISS) | [`Src/agent.py:236-260`](Src/agent.py#L236-L260) |
| `tavily_search` | Live market/RBI news (up to 3 results) | `TavilySearch` API | [`Src/agent.py:103`](Src/agent.py#L103), [`Src/agent.py:308-309`](Src/agent.py#L308-L309) |

**Short example:** You can invoke a tool directly in Python to inspect what the LLM observes:

```python
from Src.agent import calculate_metrics
print(calculate_metrics.invoke({"expression": "return on 596000 vs cost 430000"}))
# Return: (₹596,000 - ₹430,000) / ₹430,000 = +38.60%
```

---

### 4.3 Memory Architectures

**Definition.** In agentic systems, **memory** determines what past information is available when the LLM reasons:

| Memory type | Meaning | Status in this project | Code |
|---|---|---|---|
| **Working memory** | Scratchpad for the *current* question (`messages` list growing across tool calls) | **Implemented** (every run) | [`Src/agent.py:361-369`](Src/agent.py#L361-L369) |
| **Short-term memory** | Remembering earlier turns within the *same conversation session* | **Implemented** (when `session_id` is sent) | [`Src/agent.py:55`](Src/agent.py#L55), [`Src/agent.py:349-357`](Src/agent.py#L349-L357) |
| **Long-term memory** | Remembering user preferences/facts *across* separate sessions or server restarts | **Not implemented in this project** | — |

**Where it is in the code:**

- **Working memory**: inside `invoke_agent()` ([`Src/agent.py:361`](Src/agent.py#L361)), LangGraph passes the accumulating `messages` list (`HumanMessage`, `AIMessage`, `ToolMessage`) to the LLM on every loop iteration. When no `session_id` is supplied, it is discarded at the end of the call.
- **Short-term memory**: `_conversation_memory = InMemorySaver()` ([`Src/agent.py:55`](Src/agent.py#L55)) stores message history in RAM keyed by `thread_id`. When `session_id` is provided to `/main-chat` ([`app.py:231`](app.py#L231)), `/ws` ([`app.py:352`](app.py#L352)), or `invoke_agent(..., session_id=...)` ([`Src/agent.py:349-357`](Src/agent.py#L349-L357)), the agent reuses `_memory_agent` and loads that thread's prior turns.
- **Long-term memory**: **Not implemented in this project.** Note that the FAISS vector store holds static company policy PDFs (a *knowledge base*), not learned conversational memories. Also note that `InMemorySaver` lives in RAM only (cleared on server restart) and the browser UI ([`frontend/templates/main.js:219`](frontend/templates/main.js#L219)) does not currently attach a `session_id`.

**Short example (PowerShell multi-turn session):**

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/main-chat -ContentType "application/json" -Body '{"query": "Look up CLT-004", "session_id": "demo-1"}'
Invoke-RestMethod -Method Post -Uri http://localhost:8000/main-chat -ContentType "application/json" -Body '{"query": "What is her largest holding?", "session_id": "demo-1"}'
```

---

### 4.4 RAG (Retrieval-Augmented Generation)

**Definition.** LLMs do not know private company policies. **RAG** bridges this gap in two stages:

1. **Indexing (at startup)**: load PDF pages, split them into overlapping text **chunks**, convert each chunk into an **embedding** (a list of numbers capturing semantic meaning), and store them in a **vector store** (FAISS).
2. **Retrieval & Grounding (per query)**: embed the agent's search query, retrieve the top-`k` closest chunks, and return them with filenames and page numbers so the LLM answers **from the actual documents** rather than guessing.

```mermaid
flowchart LR
    subgraph Indexing ["Indexing (server startup)"]
      P["5 Policy PDFs<br/>policy_documents/"] -->|"PyPDFLoader<br/>1 Doc per page"| D["Pages + metadata"]
      D -->|"chunk_size=1000<br/>overlap=300"| C["Text chunks"]
      C -->|"text-embedding-3-small"| V[("FAISS index<br/>(in RAM)")]
    end
    subgraph Retrieval ["Retrieval (when agent calls policy_retriever_tool)"]
      Q["Policy query"] -->|embed| QV["Query vector"]
      QV -->|"top k=4 nearest chunks"| V
      V --> R["Chunks + PDF name + Page"]
      R --> L["LLM writes cited answer"]
    end
```

**Where it is in the code:**

| RAG step | Where | Configuration |
|---|---|---|
| Load PDFs | [`Src/rag_pipeline.py:43-66`](Src/rag_pipeline.py#L43-L66) | `PyPDFLoader` loads 1 `Document` per page, preserving `source` and `page` metadata |
| Chunk text | [`Src/rag_pipeline.py:68-98`](Src/rag_pipeline.py#L68-L98) | `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=300)` |
| Embed & index | [`Src/rag_pipeline.py:100-128`](Src/rag_pipeline.py#L100-L128) | `OpenAIEmbeddings("text-embedding-3-small")` (1,536 dims) → `FAISS.from_documents` |
| Create retriever | [`Src/rag_pipeline.py:130-149`](Src/rag_pipeline.py#L130-L149) | `as_retriever(search_kwargs={"k": 4})` |
| Startup wiring | [`Src/agent.py:93-99`](Src/agent.py#L93-L99) | Indexes `policy_documents/` relative to project root |
| Grounded retrieval + citations | [`Src/agent.py:236-260`](Src/agent.py#L236-L260) | Formats `[Policy Doc i: <file> | Page <n>]` |
| Structured source extraction | [`Src/agent.py:408-433`](Src/agent.py#L408-L433) | `extract_sources()` populates `AgentResponse.sources` |

**Not implemented in this project:** disk persistence in the active startup path (the index is rebuilt in RAM on every startup; [`vectordb/vectordb.py`](vectordb/vectordb.py) defines `VectorStore.save`/`load`, but nothing in the app imports it), re-ranking, hybrid keyword+vector search, and automated RAG evaluation (`ragas` is in `requirements.txt` but unused).

---

### 4.5 Planning and the System Prompt

**Definition.** **Planning** is deciding which steps to take and in what order to solve a problem. A **system prompt** is the permanent instruction block sent ahead of every user message to define the agent's persona, tool descriptions, rules, and output structure.

**Where it is in the code:** `SYSTEM_PROMPT` in [`Src/agent.py:283-305`](Src/agent.py#L283-L305) sets:
1. **Role**: senior financial analyst at Meridian Wealth Partners.
2. **Tool inventory**: concise summary of all 5 tools.
3. **Behavioral rules & briefing plan template**: e.g. *"Always check the client's risk profile before making recommendations"* and *"For briefings, structure as: Portfolio Summary → Market Context → Policy Compliance → Recommendations"*.

**How planning works here:** Planning is **implicit/reactive**—there is no separate planner module. At each turn in the loop, the LLM inspects prior tool outputs and decides the next tool call (or multiple tool calls in parallel).

**Not implemented in this project:** an explicit upfront plan-then-execute node or programmatic plan verification.

---

### 4.6 Multi-Agent Architecture

**Definition.** A **multi-agent** system divides responsibilities across multiple specialized agents (such as a *Portfolio Agent*, *Compliance Agent*, and *News Agent*), coordinated by a **supervisor** or **orchestrator** that routes tasks and combines results.

**In the main app: Not implemented in this project.** The live server uses a **single-agent** architecture (`create_financial_agent` in [`Src/agent.py:263`](Src/agent.py#L263)) where one LLM coordinates all five tools directly. (`crewai` and `autogen-agentchat` are listed in `requirements.txt` for the broader training course and are not imported anywhere.)

```mermaid
flowchart TD
    User(["User"]) --> API["FastAPI app.py<br/>/main-chat · /ws"]
    API --> Agent["Single Financial Analyst Agent<br/>(gpt-5-mini)"]
    Agent <--> DB["portfolio_lookup · market_data_search"]
    DB --- SQL[("SQLite")]
    Agent <--> Calc["calculate_metrics"]
    Agent <--> RAG["policy_retriever_tool"]
    RAG --- FAISS[("FAISS + 5 PDFs")]
    Agent <--> Web["tavily_search"]
    Web --- Net(("Web News"))
```

**Standalone teaching demo added:** To let new team members run and inspect a multi-agent pattern without altering the main app, see [`examples/multi_agent_and_hitl_demo.py:42-88`](examples/multi_agent_and_hitl_demo.py#L42-L88), which runs a Supervisor coordinating a Portfolio Specialist and a Market Specialist offline (`python examples/multi_agent_and_hitl_demo.py`).

---

### 4.7 Safety

**Definition.** **Safety** in agentic AI covers **guardrails** (rules preventing unsafe, invalid, or costly behavior), **validation**, **execution limits**, and **human-in-the-loop** approvals. Guardrails are either **hard** (enforced by code) or **soft** (requested in the prompt).

| Safety measure | Kind | What it protects against | Code |
|---|---|---|---|
| **Step limit (`MAX_AGENT_STEPS = 25`)** | Hard limit | Infinite tool-calling loops / runaway API bills | [`Src/agent.py:46`](Src/agent.py#L46), [`Src/agent.py:347`](Src/agent.py#L347) |
| **Input validation (`QueryRequest`)** | Hard validation | Missing/invalid payloads rejected with HTTP 422 | [`Src/schemas.py:22-29`](Src/schemas.py#L22-L29) |
| **Parameterized SQL (`?` placeholders)** | Hard guardrail | SQL injection from LLM-generated arguments | [`Src/db_queries.py:38-45`](Src/db_queries.py#L38-L45) |
| **Read-only fixed `SELECT` queries** | Hard guardrail | Agent cannot write arbitrary SQL or modify DB data | [`Src/db_queries.py:51-100`](Src/db_queries.py#L51-L100) |
| **No `eval()` in calculator** | Hard guardrail | Arbitrary Python code execution inside math expressions | [`Src/agent.py:201-232`](Src/agent.py#L201-L232) |
| **Fail-fast API key checks** | Hard check | Starting in a broken state; never prints secret values | [`Src/agent.py:67-76`](Src/agent.py#L67-L76) |
| **Graceful degradation on RAG failure** | Hard fallback | Server still starts if PDFs fail to index | [`Src/agent.py:93-99`](Src/agent.py#L93-L99), [`Src/agent.py:243-244`](Src/agent.py#L243-L244) |
| **Grounded-answer instructions** | Soft guardrail | Guessing policy rules or hiding missing data | [`Src/agent.py:295-305`](Src/agent.py#L295-L305) |
| **Global JSON exception handler** | Hard error handling | Unhandled crashes leaking stack traces | [`app.py:403-415`](app.py#L403-L415) |
| **Secrets excluded via `.gitignore`** | Process control | Accidentally committing `.env` API keys | [`.gitignore:3-5`](.gitignore#L3-L5) |

**Not implemented in the main app:**
- **Human-in-the-loop (HITL)** approval before actions (all main-app tools are read-only; for a standalone teaching demo of how an approval gate protects a simulated trade tool, see [`examples/multi_agent_and_hitl_demo.py:95-126`](examples/multi_agent_and_hitl_demo.py#L95-L126)).
- **Programmatic output verification** (code checking that the answer actually cites a policy or matches tool numbers).
- **API authentication, rate limiting, and strict CORS** (`allow_origins=["*"]` at [`app.py:44`](app.py#L44); `slowapi` in `requirements.txt` is unused).
- **Prompt-injection filtering** on external web search results.

---

### 4.8 Observability and Control

**Definition.** **Observability** lets engineers and users see *what* the agent did and *why* (traces, tool logs, health checks). **Control** lets operators constrain or stop execution (step budgets, timeouts, overrides).

| Mechanism | Purpose | Code |
|---|---|---|
| **Response trace (`tools_used`, `reasoning_steps`, `sources`)** | Lets REST callers audit which tools, arguments, and sources backed the answer | [`app.py:237-258`](app.py#L237-L258), [`Src/agent.py:400-433`](Src/agent.py#L400-L433) |
| **WebSocket step events (`tool_call`, `tool_result`)** | Displays each step in the browser chat UI (sent after `invoke_agent` completes) | [`app.py:354-378`](app.py#L354-L378), [`frontend/templates/main.js:69-94`](frontend/templates/main.js#L69-L94) |
| **`format_agent_trace()`** | Prints a numbered, human-readable message trace in CLI scripts | [`Src/agent.py:378-397`](Src/agent.py#L378-L397) |
| **`GET /health`** | Reports readiness of `database`, `rag_pipeline`, and `llm` | [`app.py:116-137`](app.py#L116-L137) |
| **Startup diagnostics** | Logs key presence, DB verification, and FAISS chunk/vector counts | [`app.py:51-87`](app.py#L51-L87), [`Src/rag_pipeline.py:56-147`](Src/rag_pipeline.py#L56-L147) |
| **Recursion step cap (Control)** | Hard stop at `MAX_AGENT_STEPS = 25` | [`Src/agent.py:46`](Src/agent.py#L46), [`Src/agent.py:347`](Src/agent.py#L347) |

**Not implemented in this project:** structured JSON logging (`python-json-logger` is unused; code uses `print()`), external tracing platforms (e.g. LangSmith—though LangChain supports it via `LANGSMITH_TRACING=true`), latency/token cost telemetry, token-by-token live streaming, and interactive mid-run pause/override controls in the main server.

---

## 5. Project Map: Every File, Module, Class, and Function

### Application & Core Modules

| File / Module | Classes & Functions | Agentic AI Concept(s) Implemented |
|---|---|---|
| [`Src/agent.py`](Src/agent.py) | `MAX_AGENT_STEPS`, `_conversation_memory`, `initialize_agent_components()`, `portfolio_lookup()`, `market_data_search()`, `calculate_metrics()`, `policy_retriever_tool()`, `create_financial_agent()`, `invoke_agent()`, `format_agent_trace()`, `tools_used()`, `extract_sources()` | **Core Operating Loop** (`create_agent`), **Tool Use / Function Calling** (`@tool`), **Planning & System Prompt**, **Short-Term & Working Memory** (`InMemorySaver`, `thread_id`), **Safety Limits** (`MAX_AGENT_STEPS`, fail-fast key checks, graceful degradation, no `eval()`), **RAG Grounding** (`policy_retriever_tool`, `extract_sources`), **Observability** (`format_agent_trace`, `tools_used`) |
| [`Src/rag_pipeline.py`](Src/rag_pipeline.py) | Class `RAGPipeline` (`__init__`, `load_documents`, `chunk_documents`, `build_vectorstore`, `create_retriever`, `setup_complete_pipeline`, `search`); function `initialize_rag_pipeline()` | **RAG**: PDF ingestion (`PyPDFLoader`), overlapping chunking (`RecursiveCharacterTextSplitter`), embedding (`text-embedding-3-small`), vector indexing (`FAISS`), top-`k` retrieval |
| [`Src/db_queries.py`](Src/db_queries.py) | `query_db()`, `get_client_portfolio()`, `search_market_data()`, `get_all_clients()`, `verify_database()` *(used)*; `get_client_by_id()`, `get_sector_distribution()`, `get_holding_concentration()` *(available helpers, currently unused by tools)* | **Tool Backend & Safety**: parameterized SQLite queries (`?` placeholders) preventing SQL injection, read-only `SELECT` isolation |
| [`Src/schemas.py`](Src/schemas.py) | `QueryRequest`, `AgentResponse` *(used by `app.py`)*; `PortfolioHolding`, `PortfolioSummary`, `MarketData`, `PolicyDocument`, `ToolExecutionResult`, `ConversationMessage`, `ConversationHistory`, `WebSearchResult`, `CalculationResult` *(defined schemas, currently unused)* | **Safety (Input/Output Validation)** via Pydantic models |
| [`app.py`](app.py) | `startup_event()`, `root()`, `health()`, `health_check()`, `agent_info()`, `main_chat()`, `query_agent()`, `list_clients()`, `get_client_portfolio()`, `get_market_data()`, `websocket_endpoint()`, `general_exception_handler()` | **Perceive Entry Point** (`/main-chat`, `/api/query`, `/ws`), **Control & Memory Context** (`client_id`, `session_id`), **Observability** (`/health`, `/agent-info`, traces & `sources`), **Safety** (CORS middleware, JSON error handler) |
| [`vectordb/vectordb.py`](vectordb/vectordb.py) | Class `VectorStore` (`__init__`, `add_documents`, `search`, `search_with_scores`, `get_retriever`, `save`, `load`); function `create_vectorstore_from_documents()` | **RAG Vector Persistence Wrapper** *(defined in repo, **not imported/used** by the active app)* |

### Examples, Diagnostics, Frontend, Data, and Docs

| File | Contents / Functions | Role / Concept |
|---|---|---|
| [`examples/offline_agent_loop.py`](examples/offline_agent_loop.py) | `ScriptedLLM` (`bind_tools`), `call()`, `demo_operating_loop()`, `demo_step_limit()`, `demo_short_term_memory()` | Zero-key runnable teaching demo of **Operating Loop**, **Step Limit**, and **Short-Term Memory** |
| [`examples/multi_agent_and_hitl_demo.py`](examples/multi_agent_and_hitl_demo.py) | `ScriptedLLM`, `call()`, `run_portfolio_specialist()`, `run_market_specialist()`, `demo_multi_agent_supervisor()`, `execute_rebalance_order()`, `demo_human_in_the_loop()` | Zero-key runnable teaching demo of **Multi-Agent Supervisor/Specialists** and **Human-in-the-Loop** (concepts not in the main app) |
| [`examples/run_agent.py`](examples/run_agent.py) | `SAMPLE_QUERIES`, `main()` | Live CLI runner showing **Observability** via `format_agent_trace()` |
| [`frontend/static/index.html`](frontend/static/index.html) | Chat layout, sidebar client list, reasoning toggle | Browser UI for submitting queries and inspecting traces |
| [`frontend/templates/main.js`](frontend/templates/main.js) | `connectWebSocket()`, `handleWebSocketMessage()`, `addMessage()`, `formatContent()`, `addToolExecution()`, `addToolResult()`, `updateStatus()`, `submitQuery()`, `submitQueryREST()`, `quickQuery()`, `clearChat()`, `loadClients()`, `displayClients()`, `closeModal()`, `showDetailedResponse()`, `copyToClipboard()`, `exportChat()` | WebSocket + REST client displaying tool calls, tool results, and reasoning steps |
| [`frontend/templates/style.css`](frontend/templates/style.css) | UI layout and styling | Presentation layer (no AI logic) |
| `data/meridian_wealth.db` | Tables: `clients` (5), `holdings` (23), `market_data` (10) | Structured financial data queried by SQLite tools |
| `policy_documents/*.pdf` *(and duplicate copy in `data/policy_documents/`)* | `Asset_Allocation_Policy.pdf`, `Client_Suitability_Standards.pdf`, `Quarterly_Reporting_Standards.pdf`, `Rebalancing_Protocol.pdf`, `Risk_Management_Guidelines.pdf` *(plus `data/policy_documents.zip`)* | Unstructured firm rules indexed by `Src/rag_pipeline.py` (`policy_documents/` is the active folder; `meridian_wealth.db` copies inside PDF folders are unused) |
| [`DEBUG_ENVIRONMENT.py`](DEBUG_ENVIRONMENT.py), [`TEST_STARTUP.py`](TEST_STARTUP.py) | Environment, dependency, DB, and startup checks | Setup diagnostics & **Safety** pre-flight verification |
| [`scaffold.py`](scaffold.py) | `create_directory()`, `create_file()`, `scaffold_project()` | Historical project-skeleton generator (not run at runtime) |
| [`requirements.txt`](requirements.txt), [`.gitignore`](.gitignore), [`LICENSE`](LICENSE) | Dependencies, secret exclusions, MIT license | Project configuration |
| [`API_ENDPOINTS.md`](API_ENDPOINTS.md), [`architecture.md`](architecture.md), [`QUICKSTART.md`](QUICKSTART.md), [`DELIVERABLES.md`](DELIVERABLES.md), [`FINAL_SUMMARY.md`](FINAL_SUMMARY.md), [`REFACTORING_COMPLETE.md`](REFACTORING_COMPLETE.md), [`VERIFICATION_REPORT.md`](VERIFICATION_REPORT.md), [`API_VERIFICATION_REPORT.md`](API_VERIFICATION_REPORT.md) | Prior engineering notes, endpoint specs, and refactoring reports | Historical project documentation (refer to this `README.md` for current line numbers and beginner onboarding) |

---

## 6. Assumptions and Known Gaps

1. **No live API keys in the verification environment**: Real OpenAI (`gpt-5-mini`, `text-embedding-3-small`) and Tavily calls were not executed during this audit because no `.env` keys were present. All offline demos, `extract_sources`, `get_holding_concentration`, `create_financial_agent` (with a fake chat model), SQLite queries, and FastAPI routes via `TestClient` were executed and verified.
2. **WebSocket events arrive after completion**: [`app.py:352-378`](app.py#L352-L378) waits for `agent.invoke_agent()` to finish before emitting `tool_call` and `tool_result` JSON frames—it replays the completed trace rather than streaming live tokens mid-step.
3. **Short-term memory is RAM-only and REST/WS-triggered**: `InMemorySaver` resets on server restart, and [`frontend/templates/main.js`](frontend/templates/main.js) does not currently send a `session_id` (unlike direct `/main-chat` or `/ws` JSON requests).
4. **RAG index rebuilds on every startup**: `Src/rag_pipeline.py` embeds all 5 PDFs on every server boot rather than persisting to disk.
5. **Duplicate data files**: `data/policy_documents/` mirrors `policy_documents/`, and stray copies of `meridian_wealth.db` sit inside both PDF folders; only `data/meridian_wealth.db` and `policy_documents/` are used at runtime.

---

## 7. Glossary

| Term | Simple explanation |
|---|---|
| **Agent** | An AI program that loops: perceive → reason → act with a tool → observe the result → repeat until done. |
| **Agentic AI** | Designing AI systems that plan, take actions via tools, and verify observations rather than answering in one shot. |
| **API / Endpoint** | A URL and message contract programs use to talk to each other (e.g., `POST /main-chat`). |
| **API key** | A secret credential for a paid external service like OpenAI or Tavily. Never commit it to git. |
| **Checkpointer** | A component (`InMemorySaver`) that saves conversation state after each step so a session can continue later. |
| **Chunk / Chunk overlap** | Splitting a long document into ~1,000-character pieces with 300 characters repeated at boundaries so sentences aren't sliced in half. |
| **Citation** | Naming the exact document and page (or URL) a fact came from. |
| **CORS** | Browser security rules controlling which websites may call this backend API. |
| **Deterministic** | Always produces the exact same output for the same input (Python math is deterministic; an LLM is not). |
| **Embedding** | A list of numbers (here 1,536 numbers) representing the meaning of text so similar texts sit close together. |
| **FAISS** | A fast vector-search library used here to store and query document embeddings in RAM. |
| **FastAPI** | The Python web framework serving the REST and WebSocket endpoints in `app.py`. |
| **Function calling** | The LLM outputting a structured request to invoke a named Python tool with specific arguments. |
| **Graceful degradation** | Keeping the rest of the application running when one non-critical part (like RAG) fails to initialize. |
| **Grounding** | Forcing the LLM to base answers on retrieved database rows, PDF chunks, or tool outputs instead of memory. |
| **Guardrail** | A rule or code check keeping agent behavior safe and accurate (soft = prompt instruction; hard = enforced in code). |
| **Hallucination** | When an LLM states fabricated information confidently. |
| **Human-in-the-loop (HITL)** | Requiring a human to approve or reject an agent's proposed action before it executes. |
| **LangChain / LangGraph** | Python libraries used to define `@tool` functions, load PDFs, and run the stateful ReAct agent graph. |
| **LLM (Large Language Model)** | A neural network trained on massive text corpora to predict and generate language (here `gpt-5-mini`). |
| **Long-term memory** | Persistent memory retained across separate conversations and restarts (not in this project). |
| **Message** | One entry in the agent's transcript: `HumanMessage`, `AIMessage`, or `ToolMessage`. |
| **Multi-agent system** | Multiple specialized agents collaborating under a supervisor or workflow (not in the main app; shown in `examples/multi_agent_and_hitl_demo.py`). |
| **Observability** | Being able to inspect what an agent did and why via traces, health checks, and logs. |
| **Observation** | The output returned by a tool and fed back into the LLM's context. |
| **Parameterized query** | A SQL query using `?` placeholders so user/LLM values cannot alter SQL syntax (prevents SQL injection). |
| **Planning** | Choosing the sequence of steps needed to answer a request. |
| **Prompt / System prompt** | Text sent to the LLM; the *system prompt* holds standing role instructions, tool summaries, and behavioral rules. |
| **Prompt injection** | Untrusted text (e.g., from a webpage) attempting to hijack the LLM's instructions. |
| **Pydantic** | Python data-validation library verifying API request and response schemas (`Src/schemas.py`). |
| **RAG (Retrieval-Augmented Generation)** | Searching private documents for relevant chunks first, then giving them to the LLM to generate a grounded answer. |
| **ReAct** | "Reasoning + Acting": the iterative think → act → observe loop. |
| **Recursion limit** | Maximum graph steps allowed per run (`MAX_AGENT_STEPS = 25`), preventing infinite loops. |
| **Short-term memory** | Remembering earlier turns within the same `session_id` / `thread_id`. |
| **SQL / SQLite** | A database query language (`SQL`) and a single-file relational database (`data/meridian_wealth.db`). |
| **Supervisor** | In multi-agent systems, the coordinator agent/function that delegates tasks to specialist agents. |
| **Tool** | A Python function decorated with `@tool` that the agent can request to run. |
| **Top-k** | Returning the `k` closest matching chunks from vector search (here `k = 4`). |
| **Trace** | The ordered step-by-step record of user inputs, tool calls, tool outputs, and the final answer. |
| **Vector store** | A specialized index for storing embeddings and finding nearest neighbors quickly (FAISS). |
| **WebSocket** | A persistent two-way connection (`WS /ws`) used here to push tool steps and the final reply to the browser. |
| **Working memory** | The message list accumulated during a single `agent.invoke()` run. |

---

## 8. Learning Path

Recommended reading order for a new team member:

| Step | What to read / run | What you learn | Approx. time |
|---|---|---|---|
| 1 | §1–§2 of this README | Plain-language mental model of agents vs chatbots | 15 min |
| 2 | Run & read [`examples/offline_agent_loop.py`](examples/offline_agent_loop.py) | Watch the ReAct loop, `recursion_limit`, and `InMemorySaver` run for free | 20 min |
| 3 | Run & read [`examples/multi_agent_and_hitl_demo.py`](examples/multi_agent_and_hitl_demo.py) | Contrast single-agent vs multi-agent supervision and HITL approval gates | 15 min |
| 4 | [`Src/db_queries.py`](Src/db_queries.py) | Plain Python + parameterized SQLite queries behind the tools | 15 min |
| 5 | [`Src/agent.py:109-260`](Src/agent.py#L109-L260) | How `@tool` functions, docstrings, and recovery messages work | 20 min |
| 6 | [`Src/agent.py:263-433`](Src/agent.py#L263-L433) | `SYSTEM_PROMPT`, `create_agent`, `invoke_agent`, `format_agent_trace`, `extract_sources` | 20 min |
| 7 | [`Src/rag_pipeline.py`](Src/rag_pipeline.py) | PDF loading, chunking, embeddings, and FAISS retrieval | 25 min |
| 8 | [`app.py`](app.py) and [`frontend/templates/main.js`](frontend/templates/main.js) | How FastAPI serves queries, `session_id`, `sources`, and WebSocket traces | 25 min |
| 9 | Run `python examples/run_agent.py 1` *(needs API keys)* | Observe a real LLM choosing tools and citing PDF pages | 15 min |
| 10 | Do the exercises below | Practice modifying tools, limits, memory, and RAG settings | 1–2 hr |

---

## 9. Exercises

Run all commands from `C:\all projects\financial agent` with `.venv` activated. **Exercises 1–6 require no API keys.**

### Exercise 1: Watch the Operating Loop, Step Limit, and Memory Offline
```powershell
python examples/offline_agent_loop.py
```
**Expected outcome:** Demo 1 prints a 6-step trace (`USER` → `portfolio_lookup` → JSON → `calculate_metrics` → `+33.71%` → `FINAL ANSWER`). Demo 2 stops at `recursion_limit=6`. Demo 3 prints `2`, `4`, then `2` messages in memory across `session-A` and `session-B`.

### Exercise 2: Explore Multi-Agent Supervision & Human-in-the-Loop Offline
```powershell
python examples/multi_agent_and_hitl_demo.py --interactive
```
**Expected outcome:** Demo 1 shows a Supervisor delegating to a Portfolio Specialist and a Market Specialist and combining their outputs. Demo 2 pauses before executing a simulated trade and lets you type `n` (blocked) or `y` (executed).

### Exercise 3: Call Tools Directly Like the Agent Does
```powershell
python -c "from Src.agent import portfolio_lookup; print(portfolio_lookup.invoke({'client_id': 'CLT-002'}))"
python -c "from Src.agent import market_data_search; print(market_data_search.invoke({'query': 'Banking'}))"
```
**Expected outcome:** Formatted JSON for Priya Kapoor (`Conservative`) and banking stocks—the exact string observations the LLM receives.

### Exercise 4: Test Graceful Recovery & SQL Injection Safety
```powershell
python -c "from Src.agent import portfolio_lookup; print(portfolio_lookup.invoke({'client_id': 'CLT-999'}))"
python -c "from Src.agent import portfolio_lookup; print(portfolio_lookup.invoke({'client_id': \"CLT-001' OR '1'='1\"}))"
```
**Expected outcome:** Both return `Client ... not found. Available: CLT-001, CLT-002, CLT-003, CLT-004, CLT-005` rather than crashing or leaking data, proving parameterized SQL blocks injection and helpful error strings help the agent self-correct.

### Exercise 5: Add a Step to the Scripted Loop
In [`examples/offline_agent_loop.py`](examples/offline_agent_loop.py), inside `demo_operating_loop`:
1. Import `market_data_search` from `Src.agent` and add it to `tools=[...]`.
2. Add `call("market_data_search", {"query": "IT"}, "call_3")` to `script` before the final `AIMessage`.
**Expected outcome:** The trace expands to 8 steps and `Tools used` lists 3 tools.

### Exercise 6: Expose `get_holding_concentration` as a New Tool
[`Src/db_queries.py:137`](Src/db_queries.py#L137) already defines `get_holding_concentration(client_id, ticker)`, which isn't wired to a tool yet.
1. Wrap it in a `@tool` function in `Src/agent.py` with a clear docstring.
2. Test it directly: `python -c "from Src.db_queries import get_holding_concentration; print(get_holding_concentration('clt-003', 'adanient'))"` (prints `18.65`).
3. *(With API keys)* Add it to `tools` in `create_financial_agent()` and ask `python examples/run_agent.py "What percentage of CLT-003's portfolio is ADANIENT?"`.
**Expected outcome:** The real agent selects your new tool directly based on its docstring.

### Exercise 7: Verify Short-Term Memory & Citations Over the API *(needs API keys)*
Start the server (`python app.py`) and run two turns with `"session_id": "demo-1"`, then repeat turn 2 without `session_id`:
```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:8000/main-chat -ContentType "application/json" -Body '{"query": "Summarize holdings", "client_id": "CLT-004", "session_id": "demo-1"}'
Invoke-RestMethod -Method Post -Uri http://localhost:8000/main-chat -ContentType "application/json" -Body '{"query": "Which of her stocks has the highest weight?", "session_id": "demo-1"}'
```
**Expected outcome:** Turn 2 resolves `"her"` to Sunita Reddy (`CLT-004`). Also test a policy question and verify `sources` in the JSON response lists the cited PDF file and page number.

### Exercise 8: Tune RAG Retrieval Parameters *(needs API keys)*
In [`Src/rag_pipeline.py:130`](Src/rag_pipeline.py#L130), temporarily change `k: int = 4` to `k: int = 1`, restart `app.py`, and run `python examples/run_agent.py 3`.
**Expected outcome:** Fewer policy excerpts are retrieved (`sources` shrinks), demonstrating the trade-off between **missing context** (too small `k` / `chunk_size`) and **noise/token cost** (too large).

---

*Search the codebase for `# CONCEPT:` to jump directly between this guide and the teaching comments.*
