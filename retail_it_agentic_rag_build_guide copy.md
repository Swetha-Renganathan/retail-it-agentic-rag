# Retail IT & Operations Agentic RAG Build Guide

A practical, zero-cost, privacy-first guide to building and demonstrating a local Agentic Retrieval-Augmented Generation (RAG) system using open-source tools and generic retail IT diagnostic scenarios (Point of Sale errors, inventory logs, network health checks, and external gateway timeouts).

---

## Core Architectural Patterns

1. **Adaptive-RAG (Dynamic Routing):** Dynamically routes incoming messages based on intent—answering simple or non-technical messages directly while routing technical diagnostic issues to the local vector database.
2. **CRAG (Corrective RAG):** Grades the relevance of retrieved internal documents. If local logs do not explain the issue (for example, local network circuits are healthy while an external payment gateway returns a `504` timeout), it discards irrelevant context, rewrites the query, and triggers a web fallback search.
3. **Self-RAG (Hallucination Check):** Audits the drafted diagnosis against retrieved evidence to verify grounding before presenting the final response, with a hard retry cap to prevent infinite loops.

---

## Local Technology Stack

* **LLM Runtime:** Ollama running a lightweight tool-capable model (`qwen2.5:7b` or `llama3.1:8b`) for routing, JSON grading, query rewriting, generation, and grounding checks.
* **Local Embedding Model:** `nomic-embed-text` (served via Ollama) to convert text documents into vector embeddings locally.
* **Vector Database:** `chromadb` (in-memory during verification, persisted locally on disk for the knowledge base).
* **Orchestrator:** `langgraph` to manage the cyclic state machine and conditional transitions.
* **Web Fallback:** `ddgs` (`duckduckgo-search` Python package) for API-key-free external web search.
* **User Interface:** `streamlit` for interactive testing and real-time node execution traces.

---

## Step-by-Step Build & Verification Instructions

### Step 1: Verify Your Local Stack

Before building the knowledge base or graph, confirm that your virtual environment, ChromaDB, Ollama models, `ddgs`, and LangGraph work together.

1. Ensure your virtual environment (`(.venv)`) is activated inside your project directory.
2. Create `verify_setup.py`:

```python
import chromadb
from ddgs import DDGS
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import StateGraph

# 1. Verify ChromaDB (in-memory test)
client = chromadb.EphemeralClient()
collection = client.get_or_create_collection("retail_pos_test")
collection.add(
    documents=["Register Error 44: Produce scale calibration required on lane terminal."],
    ids=["pos_err_44"],
)
print("1. ChromaDB OK:", collection.query(query_texts=["Error 44 scale"], n_results=1)["documents"])

# 2. Verify Ollama Local Embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vector = embeddings.embed_query("payment 504 gateway timeout")
print("2. Ollama Embeddings OK (dimensions):", len(vector))

# 3. Verify Ollama Local LLM (switch to "llama3.1:8b" if using Llama)
llm = ChatOllama(model="qwen2.5:7b", temperature=0)
print("3. Ollama LLM OK:", llm.invoke("Reply with the single word: READY").content)

# 4. Verify Web Fallback Search (no API key required)
search_results = DDGS().text("HTTP 504 gateway timeout meaning", max_results=1)
print("4. DDGS Search OK:", search_results[0]["title"] if search_results else "No results")

# 5. Verify LangGraph import
print("5. LangGraph OK:", StateGraph.__name__)
```

3. Run the verification script:

```bash
python verify_setup.py
```

---

### Step 2: Create & Index the Generic Retail Knowledge Base

Create synthetic retail IT reference files and index them into a persistent local ChromaDB collection.

1. Create a `data` directory inside your project folder:

```bash
mkdir data
```

2. Create the following sample files inside `data/`:

* **`data/pos_error_codes.md`**

```markdown
# POS Terminal Hardware & Software Error Manual
- **Error 44 (Produce Scale Calibration Fault):** Occurs when the integrated lane scale fails zero-weight initialization. Fix: Clear all items from the belt, press `SYS MENU > 4 > CALIBRATE`, wait 5 seconds for the confirmation chime, and reboot the lane terminal.
- **Error 19 (Handheld Barcode Scanner Timeout):** Occurs when USB-HID polling drops. Fix: Unplug the scanner cradle for 10 seconds and reconnect to Port 2.
```

* **`data/inventory_api_logs.txt`**

```text
[2026-11-24 02:15:10] INFO  InventorySyncService - Batch SKU price update completed (14,200 items, 200 OK).
[2026-11-24 02:30:04] WARN  ColdChainMonitor - Cooler #2 temperature 37.8F (within 34F-39F threshold).
[2026-11-24 02:45:00] INFO  WarehouseOrderAPI - Overnight replenishment manifest acknowledged (200 OK).
```

* **`data/store_network_status.txt`**

```text
Store Local Infrastructure Health Check:
- Primary Fiber WAN Circuit: UP (Latency: 12ms, Packet Loss: 0%)
- Backup LTE Failover Router: STANDBY / HEALTHY
- Local POS VLAN & Internal Payment Switch: OPERATIONAL
- Note: All internal store servers and switches are functioning normally. External payment processor gateways are hosted off-site.
```

3. Create `ingest_docs.py` in your root project folder:

```python
import os
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

DATA_DIR = "./data"
DB_DIR = "./retail_chroma_db"


def ingest():
    docs = []
    for filename in sorted(os.listdir(DATA_DIR)):
        filepath = os.path.join(DATA_DIR, filename)
        if os.path.isfile(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                content = f.read()
            docs.append(Document(page_content=content, metadata={"source": filename}))

    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="retail_it_kb",
        persist_directory=DB_DIR,
    )
    print(f"Successfully indexed {len(docs)} documents into {DB_DIR}.")


if __name__ == "__main__":
    ingest()
```

4. Run the ingestion script:

```bash
python ingest_docs.py
```

---

### Step 3: Build the LangGraph Cyclic State Machine

Create `agent_graph.py` to implement Adaptive-RAG routing, CRAG relevance grading with query rewriting and web fallback, and Self-RAG grounding checks with a retry cap.

#### Agent State Machine Flow

LangGraph acts as the orchestrator: it runs each node in order, evaluates the conditional edges to pick the next node, and carries the shared `GraphState` (question, documents, draft answer, loop count, trace) between nodes. The LLM only answers one small question per node; LangGraph decides where the flow goes next.

```text
START → router ──"direct"──→ direct_reply → END
           │
       "retrieve"
           ↓
        retrieve → grade_documents ──"no"──→ web_fallback ─┐
                         │                                  │
                       "yes"                                │
                         ↓                                  │
                      generate ←────────────────────────────┘
                         ↓
                 hallucination_check ──"grounded: no" (max 2 tries)──→ generate
                         │
                   "grounded: yes"
                         ↓
                        END
```

| Node | Pattern | What it does | Next step decided by |
|---|---|---|---|
| `router` | Adaptive-RAG | Classifies the message as `retrieve` or `direct` | `route_decision` |
| `direct_reply` | Adaptive-RAG | Answers greetings / non-technical messages without the vector store | Always → `END` |
| `retrieve` | RAG | Pulls the top 2 chunks from ChromaDB | Always → `grade_documents` |
| `grade_documents` | CRAG | Grades whether local docs explain the issue | `decide_after_grading` |
| `web_fallback` | CRAG | Rewrites the query and runs a DuckDuckGo search | Always → `generate` |
| `generate` | RAG | Drafts the diagnosis from local docs or web context | Always → `hallucination_check` |
| `hallucination_check` | Self-RAG | Verifies the draft is grounded in the evidence | `decide_after_self_rag` (ends when grounded or after 2 attempts) |

The loop from `hallucination_check` back to `generate` is what makes this a *cyclic* state machine rather than a linear RAG chain; the `loop_count >= 2` cap prevents infinite retries.

```python
import json
from typing import List, Literal, TypedDict
from ddgs import DDGS
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langgraph.graph import END, START, StateGraph

MODEL_NAME = "qwen2.5:7b"  # Switch to "llama3.1:8b" if preferred
DB_DIR = "./retail_chroma_db"

llm = ChatOllama(model=MODEL_NAME, temperature=0)
json_llm = ChatOllama(model=MODEL_NAME, temperature=0, format="json")
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(
    collection_name="retail_it_kb",
    embedding_function=embeddings,
    persist_directory=DB_DIR,
)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})


class GraphState(TypedDict):
    question: str
    search_query: str
    documents: List[str]
    web_context: str
    generation: str
    docs_relevant: str
    is_grounded: str
    loop_count: int
    trace: List[str]


def router_node(state: GraphState):
    prompt = (
        "You are a Retail IT router. Classify if the user message requires checking "
        "POS manuals, store logs, or outage data ('retrieve'), or if it is a simple "
        "greeting or non-technical message ('direct'). "
        'Respond strictly in JSON: {"route": "retrieve"} or {"route": "direct"}.\n\n'
        f"Message: {state['question']}"
    )
    res = json.loads(json_llm.invoke(prompt).content)
    route = res.get("route", "retrieve")
    return {
        "search_query": state["question"],
        "loop_count": 0,
        "trace": state.get("trace", []) + [f"1. Adaptive Router -> Decision: `{route}`"],
    }


def route_decision(state: GraphState) -> Literal["retrieve", "direct_reply"]:
    last_trace = state["trace"][-1]
    return "direct_reply" if "`direct`" in last_trace else "retrieve"


def direct_reply_node(state: GraphState):
    reply = llm.invoke(f"Reply concisely as a helpful Retail IT assistant: {state['question']}").content
    return {
        "generation": reply,
        "trace": state["trace"] + ["-> Direct Reply generated (skipped vector store)"],
    }


def retrieve_node(state: GraphState):
    docs = retriever.invoke(state["search_query"])
    doc_texts = [f"[{d.metadata.get('source', 'doc')}]\n{d.page_content}" for d in docs]
    return {
        "documents": doc_texts,
        "trace": state["trace"] + [f"2. Retrieve Node -> Pulled {len(doc_texts)} local doc(s) for '{state['search_query']}'"],
    }


def grade_documents_node(state: GraphState):
    joined_docs = "\n\n".join(state["documents"])
    prompt = (
        "You are a CRAG relevance grader. Determine if the retrieved documents "
        "contain the root cause or fix for the user's issue. If the documents only "
        "show local networks are healthy while the user reports an external payment or "
        "gateway timeout (such as a 504 error), mark relevant as 'no'. "
        'Respond strictly in JSON: {"relevant": "yes"} or {"relevant": "no"}.\n\n'
        f"Issue: {state['question']}\n\nRetrieved Docs:\n{joined_docs}"
    )
    res = json.loads(json_llm.invoke(prompt).content)
    relevant = res.get("relevant", "no")
    return {
        "docs_relevant": relevant,
        "trace": state["trace"] + [f"3. CRAG Document Grader -> Relevant: `{relevant}`"],
    }


def decide_after_grading(state: GraphState) -> Literal["generate", "web_fallback"]:
    return "generate" if state["docs_relevant"] == "yes" else "web_fallback"


def web_fallback_node(state: GraphState):
    rewrite_prompt = (
        "Rewrite this retail IT issue into a concise 4-6 word web search query to check "
        "for external service outages or HTTP error causes. Return ONLY the query text.\n\n"
        f"Issue: {state['question']}"
    )
    better_query = llm.invoke(rewrite_prompt).content.strip().strip('"')
    results = DDGS().text(better_query, max_results=3)
    web_snippets = (
        "\n".join([f"- {r['title']}: {r['body']}" for r in results])
        if results
        else "No external search results returned."
    )

    return {
        "search_query": better_query,
        "documents": [],
        "web_context": web_snippets,
        "trace": state["trace"] + [f"4. CRAG Fallback -> Rewrote query to '{better_query}' & ran DuckDuckGo search"],
    }


def generate_node(state: GraphState):
    context = "\n\n".join(state.get("documents", [])) or state.get("web_context", "")
    prompt = (
        "You are a Retail IT Diagnostic Assistant. Write a clear root-cause diagnosis "
        "and step-by-step action plan using ONLY the provided evidence.\n\n"
        f"Issue: {state['question']}\n\nVerified Evidence:\n{context}"
    )
    answer = llm.invoke(prompt).content
    next_count = state.get("loop_count", 0) + 1
    return {
        "generation": answer,
        "loop_count": next_count,
        "trace": state["trace"] + [f"5. Generator Node -> Drafted diagnosis (attempt {next_count})"],
    }


def hallucination_check_node(state: GraphState):
    context = "\n\n".join(state.get("documents", [])) or state.get("web_context", "")
    prompt = (
        "You are a Self-RAG fact checker. Verify whether the draft diagnosis is strictly "
        "supported by the provided evidence without invented steps. "
        'Respond strictly in JSON: {"grounded": "yes"} or {"grounded": "no"}.\n\n'
        f"Evidence:\n{context}\n\nDraft Diagnosis:\n{state['generation']}"
    )
    res = json.loads(json_llm.invoke(prompt).content)
    grounded = res.get("grounded", "yes")
    return {
        "is_grounded": grounded,
        "trace": state["trace"] + [f"6. Self-RAG Hallucination Check -> Grounded: `{grounded}`"],
    }


def decide_after_self_rag(state: GraphState) -> Literal["end", "regenerate"]:
    if state["is_grounded"] == "yes" or state["loop_count"] >= 2:
        return "end"
    return "regenerate"


def build_agent():
    workflow = StateGraph(GraphState)

    workflow.add_node("router", router_node)
    workflow.add_node("direct_reply", direct_reply_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("web_fallback", web_fallback_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("hallucination_check", hallucination_check_node)

    workflow.add_edge(START, "router")
    workflow.add_conditional_edges("router", route_decision)
    workflow.add_edge("direct_reply", END)
    workflow.add_edge("retrieve", "grade_documents")
    workflow.add_conditional_edges("grade_documents", decide_after_grading)
    workflow.add_edge("web_fallback", "generate")
    workflow.add_edge("generate", "hallucination_check")
    workflow.add_conditional_edges(
        "hallucination_check",
        decide_after_self_rag,
        {"end": END, "regenerate": "generate"},
    )

    return workflow.compile()
```

---

### Step 4: Build the Streamlit UI & Run Edge-Case Tests

Create `app.py` to visualize active nodes and test both a direct local retrieval path and a fallback path.

1. Create `app.py`:

```python
import streamlit as st
from agent_graph import build_agent

st.set_page_config(page_title="Retail IT Agentic RAG", layout="wide")
st.title("Retail IT & Operations Diagnostic Agent")
st.caption("Local Stack: Ollama + ChromaDB + LangGraph + DuckDuckGo Fallback")

agent = build_agent()

col1, col2 = st.columns(2)
with col1:
    if st.button("Test 1: Direct Hit (POS Scale Error 44)"):
        st.session_state["query"] = "Register 2 crashed with Error 44 when weighing produce. What is the fix?"
with col2:
    if st.button("Test 2: Fallback Loop (Payment 504 Timeout)"):
        st.session_state["query"] = "Card payments are failing on all registers with a 504 Gateway Timeout. Are our local servers down?"

query = st.text_input("Enter issue report:", value=st.session_state.get("query", ""))

if st.button("Run Diagnostic Agent", type="primary") and query:
    with st.spinner("Executing local state graph..."):
        result = agent.invoke({"question": query, "trace": []})

    st.subheader("Agent Execution Trace (Active Nodes)")
    for step in result["trace"]:
        st.markdown(f"- {step}")

    st.subheader("Final Root-Cause Diagnosis & Action Plan")
    st.markdown(result["generation"])
```

2. Run the Streamlit app:

```bash
streamlit run app.py
```

3. Test both scenarios:
   * **Direct Hit:** `Register 2 crashed with Error 44 when weighing produce. What is the fix?` (Retrieves `pos_error_codes.md`, grades relevant as `yes`, answers from local documentation).
   * **Fallback Loop:** `Card payments are failing on all registers with a 504 Gateway Timeout. Are our local servers down?` (Retrieves `store_network_status.txt`, grades local relevance as `no`, rewrites the query, and runs `ddgs` search).

---

### Step 5: Presentation Prep, Timing & Dry Run

* **Slide Structure (10–12 Slides):**
  1. Title & Agenda
  2. The "Naive RAG" Wall (single-pass limitations)
  3. Enter Agentic RAG (active reasoning control loop)
  4. Core Architectural Patterns (Adaptive-RAG, CRAG, Self-RAG)
  5. State Machines & Graphs (cyclic graphs vs. linear chains)
  6. Local System Architecture (can be exported via `build_agent().get_graph().draw_mermaid_png(output_file_path="graph.png")`)
  7–8. Live Demonstration (Direct Hit vs. Self-Correction / Web Fallback)
  9. Real-World Engineering Tradeoffs (latency, JSON/token constraints, loop caps)
  10. Getting Started & Next Steps
  11. Q&A
* **Session Pacing & Backup:**
  * Target a 30–45 minute session (for example, 20 minutes talk, 15 minutes live demo, 10 minutes Q&A).
  * Record a screen-capture backup of both demo scenarios in case local hardware speed or live network issues affect the walkthrough.