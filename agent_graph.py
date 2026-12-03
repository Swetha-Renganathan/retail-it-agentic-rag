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
